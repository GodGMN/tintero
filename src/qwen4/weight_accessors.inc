// Shared GGUF metadata and row accessors. Included after Weights::Impl.
const Arch& Weights::arch() const {
    return impl_->arch;
}

bool Weights::has(const std::string& name) const {
    return impl_->tensors.count(name) != 0 || impl_->meta_get(name) != nullptr;
}

std::vector<int64_t> Weights::dims(const std::string& name) const {
    const auto& shape = impl_->get(name).info->shape;
    return {shape.begin(), shape.end()};
}

int64_t Weights::integer(const std::string& key) const {
    return as_integer(impl_->metadata(key), key);
}

float Weights::number(const std::string& key) const {
    const auto& value = impl_->metadata(key);
    if (!value.is_num()) throw std::runtime_error("Qwen4: expected number for " + key);
    if (value.type == strata::MetaType::F32 || value.type == strata::MetaType::F64) return value.f;
    return static_cast<float>(as_integer(value, key));
}

std::vector<int64_t> Weights::integers(const std::string& key) const {
    const auto& meta = impl_->metadata(key);
    if (meta.type != strata::MetaType::ARRAY) throw std::runtime_error("Qwen4: expected array for " + key);
    strata::MetaValue full;
    const auto* array = &meta;
    if (meta.items.size() != meta.count && !impl_->files.empty()) {
        impl_->files[0]->get_full(key, full);
        array = &full;
    }
    std::vector<int64_t> out;
    out.reserve(array->items.size());
    const bool bool_flags = array->elem == strata::MetaType::BOOL && key == impl_->arch.key("attention.recurrent_layers");
    for (const auto& item : array->items) out.push_back(bool_flags ? int64_t(item.u != 0) : as_integer(item, key));
    return out;
}

Vec Weights::row(const std::string& name, int64_t index) {
    const auto& t = impl_->get(name);
    if (index < 0 || uint64_t(index) >= t.rows) throw std::out_of_range("Qwen4: row outside " + name);
    Vec result(t.width);
    unpack_rows(t, index, 1, result);
    return result;
}

Vec Weights::tensor(const std::string& name) {
    const auto& t = impl_->get(name);
    const auto elements = product(t.width, t.rows, name);
    if (elements > 16 * 1024 * 1024) throw std::runtime_error("Qwen4: host tensor too large: " + name);
    Vec result(elements);
    unpack_rows(t, 0, t.rows, result);
    return result;
}
