// Instrumentation for the private IQ reuse experiments, on the engine's stream.
#pragma once
#include "reuse.cuh"

namespace nemo::reuse {
#ifdef NANO_REUSE_IQ3
constexpr bool iq3 = true;
#else
constexpr bool iq3 = false;
#endif
constexpr int iq3_flag = 16384;
constexpr int plan_size = iq3 ? 8 : 6;
using Key = std::tuple<int,int,int>; // batch, input width, GGUF type
std::map<Key,std::array<double,methods>> costs;
std::map<Key,std::array<int,3>> plan;
std::ofstream log, coverage;
int *counts = nullptr, calls = 0;
constexpr int layers = 28, max_calls = 32*layers;
std::array<int, max_calls> batch_size, up_type, down_type;
bool replay = false;
std::string task;

void read_plan(const char* file, int expected) {
    std::ifstream in(file);
    int n, cols, type, p, q, b;
    while (in >> n >> cols >> type >> p >> q >> b) {
        if (p<1 || p>3 || q<4 || q>6 || (b && b!=p && b!=q) || plan.contains({n,cols,type}))
            throw std::runtime_error("invalid or duplicate variant");
        plan[{n,cols,type}] = {p,q,b};
    }
    if (!in.eof() || int(plan.size())!=expected) throw std::runtime_error("invalid reuse plan");
}

void setup(bool trace) {
    // IQ3 always uses the locked IQ2 plan, even while calibrating IQ3.
    replay = trace || iq3;
    if (replay) {
        read_plan("reuse.txt",6);
        if (trace && iq3) read_plan("iq3.txt",plan_size);
        ok(hipMalloc(&counts, max_calls*experts*sizeof(int)));
        coverage.open("coverage.csv");
        coverage << "case,chunk,layer,batch,up,down,active,tiles,pairs,quads,left2,left1,paired_routes,quad_routes\n";
    }
    if (!trace) {
        const size_t items = iq3 ? 2048*selected*latent : tiles::capacity;
        ok(hipMalloc(&tiles::reference, items*4));
        ok(hipMalloc(&tiles::errors, 4));
        ok(hipEventCreate(&tiles::start)); ok(hipEventCreate(&tiles::stop));
        log.open(iq3 ? "iq3.csv" : "reuse.csv");
        log.precision(10);
        log << "batch,layer,cols,type,tiles,pairs,quads,items,id,mismatch,t0,t1,t2,t3,t4,t5\n";
    }
}

void freeze() {
    ok(hipDeviceSynchronize());
    ok(hipFree(tiles::reference)); ok(hipFree(tiles::errors));
    ok(hipEventDestroy(tiles::start)); ok(hipEventDestroy(tiles::stop));
    log.close();
    std::ofstream out(iq3 ? "iq3.txt" : "reuse.txt");
    for (const auto& [key, ms] : costs) {
        auto best = [&](int a, int b) {
            return int(std::min_element(ms.begin()+a,ms.begin()+b)-ms.begin());
        };
        int p = best(1,4), q = best(4,7), b = best(0,7);
        if (ms[b] >= .98*ms[0]) b = 0;
        plan[key] = {p,q,b};
        const auto [batch,cols,type] = key;
        out << batch << ' ' << cols << ' ' << type << ' ' << p << ' ' << q << ' ' << b << '\n';
    }
    out.close();
    if (!log || !out || plan.size()!=plan_size) throw std::runtime_error("missing calibration");
}

void begin(const std::string& tag) { task = tag; calls = 0; }

void finish() {
    if (!replay || !(profile_mask & best_flag)) return;
    std::vector<int> data(calls*experts);
    ok(hipMemcpy(data.data(), counts, data.size()*sizeof(int), hipMemcpyDeviceToHost));
    for (int i=0; i<calls; ++i) {
        int total = 0, active = 0, tiles = 0, pairs = 0, quads = 0, pair_routes = 0, quad_routes = 0;
        for (int e=0; e<experts; ++e) {
            const int c = data[i*experts+e], t = (c+15)/16;
            if (c<0 || c>batch_size[i]) throw std::runtime_error("invalid expert count");
            total += c;
            active += c>0;
            tiles += t;
            pairs += t/2;
            quads += t/4;
            pair_routes += std::min(c,32*(t/2));
            quad_routes += std::min(c,64*(t/4));
        }
        if (total != batch_size[i]*selected) throw std::runtime_error("missing expert");
        coverage << task << ',' << i/layers << ',' << i%layers << ',' << batch_size[i] << ','
                 << up_type[i] << ',' << down_type[i] << ',' << active << ',' << tiles << ','
                 << pairs << ',' << quads << ',' << pairs-2*quads << ',' << tiles-2*pairs << ','
                 << pair_routes << ',' << quad_routes << '\n';
    }
    coverage.flush();
    if (!coverage) throw std::runtime_error("coverage write failed");
}

void close() {
    if (replay) { ok(hipFree(counts)); coverage.close(); }
}

int current_tiles, pairs, quads;
// CPU oracle for both lists. Verify route uniqueness and expert identity
// against the input router IDs rather than relying on padding or pointers.
void check(const int* ids, const int* groups, int count, hipStream_t stream) {
    std::vector<int> index(count), meta(offset(count,4)+1+bound(count));
    ok(hipMemcpyAsync(index.data(),ids,count*4,hipMemcpyDeviceToHost,stream));
    ok(hipMemcpyAsync(meta.data(),groups,meta.size()*4,hipMemcpyDeviceToHost,stream));
    ok(hipStreamSynchronize(stream));
    int freq[experts]{};
    for (int e : index) {
        if (e<0 || e>=experts) throw std::runtime_error("invalid expert");
        ++freq[e];
    }
    current_tiles = meta[0];
    if (current_tiles<=0 || current_tiles>bound(count)) throw std::runtime_error("tile count");
    for (int width : {2,4}) {
        const int* jobs = meta.data()+offset(count,width);
        int job = 0, tile = 0, full = 0;
        std::vector<int> seen(count);
        for (int e=0; e<experts; ++e) {
            int left = freq[e];
            while (left>0) {
                if (++job>bound(count)) throw std::runtime_error("excess jobs");
                const int start = jobs[job]>>3, span = jobs[job]&7;
                const int rem = (left+15)/16;
                if (start!=tile || span!=(rem>=width ? width : rem>=2 ? 2 : 1)
                    || start+span>current_tiles) throw std::runtime_error("incorrect IQ2 job");
                full += span==width;
                for (int j=0; j<span*16; ++j) {
                    const int slot = meta[1+start*16+j];
                    if (j>=left ? slot!=-1 : slot<0 || slot>=count || index[slot]!=e || ++seen[slot]!=1)
                        throw std::runtime_error("wrong slot, padding or expert");
                }
                tile += span;
                left -= span*16;
            }
        }
        if (tile!=current_tiles || job!=jobs[0] || std::count(seen.begin(),seen.end(),1)!=count)
            throw std::runtime_error("incomplete IQ2 schedule");
        (width==2 ? pairs : quads) = full;
    }
}

void schedule(const int* ids, int count, int* groups, int up, int down, hipStream_t stream) {
    if (calls>=max_calls) throw std::runtime_error("too many IQ2 calls");
    batch_size[calls] = count/selected;
    up_type[calls] = up;
    down_type[calls] = down;
    // Both IQ3 arms use the same IQ2 grouping and count collection.
    group_shared<<<1,experts,0,stream>>>(ids,count,groups,counts ? counts+calls*experts : nullptr);
    if (profile_mask & probe_flag) check(ids,groups,count,stream);
    ++calls;
}

template<int Cols>
void project(const Projections& mv, int type, float* y, int count,
             const uint8_t* const* routes, const int* groups) {
    constexpr int rows = Cols == latent ? hidden : latent;
    const int batch = count/selected;
    if ((type==18 && (!iq3 || !(profile_mask & (iq3_flag|probe_flag)))) ||
        (batch!=512 && batch!=2048) ||
        !(profile_mask & (probe_flag|pair_flag|quad_flag|best_flag))) {
        iq_trial::project<Cols>(mv,type,y,count,routes,groups);
        return;
    }
    const Key key{batch,Cols,type};
    if constexpr (Cols==latent) {
        auto& w = iq_trial::scratch;
        iq_trial::gather<Cols><<<dim3(Cols/256,bound(count)),dim3(32,16),0,mv.stream>>>(
            groups,mv.q,mv.scales,w.packed,w.ds);
    }
    auto run = [&](int id, float* dst) {
        if (type==16) launch<16,Cols>(id,mv,dst,count,routes,groups);
        else if (type==17) {
            if constexpr (Cols==latent) launch<17,Cols>(id,mv,dst,count,routes,groups);
            else throw std::runtime_error("unexpected IQ2_XS down");
        } else if (type==18) {
            if constexpr (iq3 && Cols==hidden) launch<18,Cols>(id,mv,dst,count,routes,groups);
            else throw std::runtime_error("unexpected IQ3 direction");
        } else throw std::runtime_error("unexpected IQ type");
    };
    if (!(profile_mask & probe_flag) || (iq3 && type!=18)) {
        const int col = profile_mask & pair_flag ? 0 : profile_mask & quad_flag ? 1 : 2;
        run(plan.at(key)[col],y);
        return;
    }
    const int items = rows*count;
    if (items>(iq3 ? 2048*selected*latent : tiles::capacity))
        throw std::runtime_error("IQ reference capacity");
    const int layer = (calls-1)%layers;
    run(0,static_cast<float*>(tiles::reference));
    for (int i=0; i<methods; ++i) {
        ok(hipMemsetAsync(y,255,items*4,mv.stream));
        run(i,y);
        ok(hipMemsetAsync(tiles::errors,0,4,mv.stream));
        tiles::compare<<<1024,256,0,mv.stream>>>(static_cast<unsigned*>(tiles::reference),
            reinterpret_cast<unsigned*>(y),items,tiles::errors);
        unsigned changed = 0;
        ok(hipMemcpyAsync(&changed,tiles::errors,4,hipMemcpyDeviceToHost,mv.stream));
        ok(hipStreamSynchronize(mv.stream));
        if (changed) throw std::runtime_error("IQ output differs");
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    float ms[methods][rounds];
    for (int r=0; r<rounds; ++r) for (int j=0; j<methods; ++j) {
        const int i = (layer + (r/2)*3 + (r%2 ? methods-1-j : j))%methods;
        ok(hipEventRecord(tiles::start,mv.stream));
        run(i,y);
        ok(hipEventRecord(tiles::stop,mv.stream));
        ok(hipEventSynchronize(tiles::stop));
        ok(hipEventElapsedTime(&ms[i][r],tiles::start,tiles::stop));
        if (j%2 || j==methods-1) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    for (int i=0; i<methods; ++i) {
        log << batch << ',' << layer << ',' << Cols << ',' << type << ',' << current_tiles << ','
            << pairs << ',' << quads << ',' << items << ',' << i << ",0";
        for (auto v:ms[i]) log << ',' << v;
        log << '\n';
        std::sort(ms[i],ms[i]+rounds);
        costs[key][i] += .5*(double(ms[i][2])+ms[i][3]);
    }
    log.flush();
    ok(hipMemcpyAsync(y,tiles::reference,items*4,hipMemcpyDeviceToDevice,mv.stream));
}
} // namespace nemo::reuse
