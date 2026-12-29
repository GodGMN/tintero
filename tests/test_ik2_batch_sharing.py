"""Offline checks for STOP accounting and the batch-sharing trace parser."""
import io
import queue
from types import SimpleNamespace
import unittest

from ik2_batch_sharing import EXPECTED_RIDS, MIB, check_shutdown, interrupt, receive, trace

PAGE = 32 * MIB
TRACE_FIELDS = (
    "event rid slot serial pos readers ms copied cow host evictions expired device "
    "aliases pages blocked age_ms fence"
).split()


def render(events):
    lines = []
    for event in events:
        fields = {key: event.get(key, 0) for key in TRACE_FIELDS}
        fields["event"] = event.get("event", "")
        fields["pages"] = event.get("pages", "-")
        lines.append(
            "ik2 batch prefix: "
            + " ".join(f"{key}={fields[key]}" for key in TRACE_FIELDS)
        )
    return "\n".join(lines)


def build_trace(mode):
    events, live, borrowed = [], {}, set()
    fence = serial = 0

    def emit(event, rid, slot, ticket, **kw):
        nonlocal fence
        if event != "admit":
            fence += 1
        used = {p for pages in live.values() for p in pages}
        events.append(dict(event=event, rid=rid, slot=slot, serial=ticket, readers=len(borrowed),
                           device=len(used) * PAGE, fence=fence, **kw))

    def cohort(first, count, common=0, half=False, restored=0):
        nonlocal serial
        tickets = []
        for slot in range(count):
            rid = first + slot
            serial += 1
            tickets.append((rid, slot, serial))
            emit("admit", rid, slot, serial)
            aliases = common if mode == "share" and slot else 0
            size = 2 if first in (10, 20, 30, 40) or (first == 91 and not restored) else 3
            # A second admission of RID 91 gets fresh allocation serials.
            base = 9200 if first == 91 and restored else first * 100
            pages = [base + 10 * slot + offset for offset in range(size)]
            if aliases:
                pages[:aliases] = live[0][:aliases]
            live[slot] = pages
            pos = 0 if rid == 10 else restored
            if pos:
                borrowed.add(slot)
            emit("bind", rid, slot, serial, pages=",".join(map(str, pages)),
                 aliases=aliases, pos=pos,
                 cow=16 * MIB if aliases and half else 0)
            if rid in (10, 40):
                emit("save", rid, slot, serial, pos=3072 if rid == 10 else 4096)
        for ticket in tickets:
            del live[ticket[1]]
            emit("release", *ticket)
            borrowed.discard(ticket[1])

    cohort(10, 4, 1, True, 3072)
    cohort(20, 4, 1, True, 3072)
    cohort(30, 1)
    cohort(40, 1)
    cohort(50, 4, 2, restored=4096)
    cohort(60, 1)
    cohort(70, 1, restored=4096)
    cohort(80, 1, restored=4096)
    cohort(91, 1)
    cohort(91, 1, restored=4096)
    cohort(101, 4, 2, restored=4096)
    assert {e["rid"] for e in events if e["event"] == "bind"} == EXPECTED_RIDS
    return events


class InterruptTest(unittest.TestCase):
    def exercise(
        self, *, emitted=(), duplicate="ERR 91 duplicate",
        done="DONE 91 0 3 0 0 cancel 0 0 0", reply_pp="PP 91 4097 4097 0 0 4096",
        reply=("T 91 99",), reply_done="DONE 91 1 4097 0 0 stop 0 0 4096",
        readers=None, first_pp="PP 91 2 3 0 0 0",
    ):
        hot = [4] * 4097
        plans = [
            ("edit", [[7, 8, 9]], 16, [0]),
            ("read", [hot] * 4, 20, [4096] * 4),
        ]
        if readers is None:
            readers = [
                *(f"PP {rid} 4097 4097 0 0 4096" for rid in range(101, 105)),
                *(f"T {rid} 15" for rid in range(101, 105)),
            ]
        lines = [first_pp, *emitted]
        if duplicate is not None:
            lines.append(duplicate)
        lines.append(done)
        if reply_pp is not None:
            lines.append(reply_pp)
        lines.extend(reply)
        if reply_done is not None:
            lines.append(reply_done)
        lines.extend(readers)
        stream = SimpleNamespace(stdin=io.StringIO())
        iterator = iter(lines)
        interrupt(stream, lambda: next(iterator).split(), plans, [99])
        return stream.stdin.getvalue().splitlines()

    def test_in_flight_or_empty(self):
        for n in (0, 1, 3):
            with self.subTest(n=n):
                commands = self.exercise(
                    emitted=["T 91 23"] * n,
                    done=f"DONE 91 {n} 3 0 0 cancel 0 0 0",
                )
                self.assertIn("STOP 91", commands)

    def test_duplicate_and_stop_accounting(self):
        for kwargs in (
            {"first_pp": "PP 91 2 3 0 0 1"},
            {"first_pp": "PP 91 2 4 0 0 0"},
            {"duplicate": None},
            {"duplicate": "ERR 91 other"},
            {"emitted": ["T 91 23"],
             "done": "DONE 91 0 3 0 0 cancel 0 0 0"},
            {"done": "DONE 91 0 2 0 0 cancel 0 0 0"},
            {"done": "DONE 91 0 3 0 0 cancel 0 0 1"},
            {"done": "DONE 91 0 3 0 0 stop 0 0 0"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError):
                self.exercise(**kwargs)

    def test_unrelated_or_stale_response(self):
        for token, count, reason in (
            ("T 92 3", 1, "cancel"),
            ("T 91 3", 0, "cancel"),
            ("T 91 3", 1, "stop"),
        ):
            with self.subTest(token=token, count=count, reason=reason):
                with self.assertRaises(AssertionError):
                    self.exercise(
                        emitted=[token],
                        done=f"DONE 91 {count} 3 0 0 {reason} 0 0 0",
                    )

    def test_reentry_accounting_and_prefill(self):
        for kwargs in (
            {"reply_pp": None},
            {"reply_pp": "PP 91 4097 4097 0 0 0"},
            {"reply": ("T 91 98",)},
            {"reply_done": "DONE 91 2 4097 0 0 stop 0 0 4096"},
            {"reply_done": "DONE 91 1 4096 0 0 stop 0 0 4096"},
            {"reply_done": "DONE 91 1 4097 0 0 cancel 0 0 4096"},
            {"reply_done": "DONE 91 1 4097 0 0 stop 0 0 2048"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError):
                self.exercise(**kwargs)

    def test_reader_protocol(self):
        with self.assertRaises(AssertionError):
            self.exercise(readers=["T 101 15"])
        with self.assertRaisesRegex(AssertionError, "reader finished before QUIT"):
            self.exercise(readers=["DONE 101 1 4097 0 0 length 0 0 4096"])
        with self.assertRaisesRegex(AssertionError, "foreign reader"):
            self.exercise(
                readers=[
                    "PP 100 4097 4097 0 0 4096",
                    "T 100 15",
                ]
            )
        with self.assertRaisesRegex(AssertionError, "bad reader prefill"):
            self.exercise(
                readers=[
                    "PP 101 4097 4097 0 0 0",
                    "T 101 15",
                ]
            )

    def test_shutdown_drains_in_flight_tokens_but_rejects_late_completion(self):
        def replay(output, shared=True):
            lines = queue.Queue()
            receive(io.StringIO(output), lines)
            check_shutdown(lines, shared)
            self.assertTrue(lines.empty())

        replay("", False)
        replay("T 104 17\nT 101 29\n")
        for output, shared in (
            ("T 101 17\nDONE 102 1 4097 0 0 stop 0 0 4096\n", True),
            ("T 91 4\n", True),
            ("ERR 104 duplicate\n", True),
            ("T 104 17\n", False),
        ):
            with self.subTest(output=output), self.assertRaisesRegex(AssertionError, "shutdown"):
                replay(output, shared)


class TraceTest(unittest.TestCase):
    def test_denies_wrong_page_order_and_unapproved_boundaries(self):
        for rid, kind, change, reason in (
            (104, "bind", {"pages": "10101,10100,10132"}, "different allocations"),
            (104, "bind", {"pages": "10100,10102,10132"}, "different allocations"),
            (104, "bind", {"pages": "10100,10101"}, "wrong reservation size"),
            (104, "bind", {"cow": 16 * MIB}, "wrong half-page transfer"),
            (30, "bind", {"pages": "3000"}, "wrong reservation size"),
            (30, "bind", {"host": 768 * MIB + 1}, "host budget exceeded"),
            (40, "admit", {"fence": 0}, "missing synchronization"),
            (40, "save", {"expired": 1}, "unexpected checkpoint loss"),
            (104, "bind", {"pos": 0}, "wrong restored prefix"),
            (30, "bind", {"pos": 3072}, "wrong restored prefix"),
            (10, "save", {"pos": 1024}, "unexpected saved prefixes"),
            (102, "bind", {"readers": 0}, "reader accounting"),
            (103, "release", {"readers": 0}, "reader accounting"),
        ):
            events = build_trace("share")
            event = next(e for e in events if e["rid"] == rid and e["event"] == kind)
            event.update(change)
            with self.subTest(rid=rid, change=change), self.assertRaisesRegex(AssertionError, reason):
                trace(render(events), "share")

    def test_accepts_copy_and_share_lifecycles(self):
        for mode in ("copy", "share"):
            with self.subTest(mode=mode):
                trace(render(build_trace(mode)), mode)

    def test_rejects_retired_page_serials(self):
        for mode in ("copy", "share"):
            events = build_trace(mode)
            binds = {e["rid"]: e for e in events if e["event"] == "bind"}
            binds[30]["pages"] = binds[10]["pages"]
            with self.subTest(mode=mode), self.assertRaisesRegex(AssertionError, "retired page"):
                trace(render(events), mode)

    def test_rejects_restore_before_save(self):
        for mode in ("copy", "share"):
            events = build_trace(mode)
            save = next(e for e in events if e["event"] == "save" and e["rid"] == 10)
            events.remove(save)
            reader = next(e for e in events if e["event"] == "bind" and e["rid"] == 11)
            save.update(device=reader["device"], readers=reader["readers"])
            events.insert(events.index(reader) + 1, save)
            for fence, event in enumerate(events):
                event["fence"] = fence
            with self.subTest(mode=mode), self.assertRaisesRegex(AssertionError, "restore before save"):
                trace(render(events), mode)

    def test_rejects_independent_faults(self):
        cases = []

        events = build_trace("share")
        first = next(
            e["serial"] for e in events if e["rid"] == 91 and e["event"] == "bind"
        )
        for event in events:
            if event["rid"] == 91:
                event["serial"] = first
        cases.append(("stale lease", "share", events))

        events = build_trace("share")
        del events[-1]
        cases.append(("leaked or missing binding", "share", events))

        events = build_trace("share")
        events[2]["fence"] = events[1]["fence"]
        cases.append(("missing synchronization", "share", events))

        events = build_trace("share")
        events[1]["device"] = PAGE
        cases.append(("page accounting", "share", events))

        events = build_trace("share")
        event = next(e for e in events if e["rid"] == 12 and e["event"] == "bind")
        event["pages"] = "1000,1011"
        cases.append(("tail alias", "share", events))

        events = build_trace("share")
        event = next(e for e in events if e["rid"] == 11 and e["event"] == "bind")
        event["aliases"] = 2
        cases.append(("wrong alias count", "share", events))

        events = build_trace("share")
        event = next(e for e in events if e["rid"] == 11 and e["event"] == "bind")
        event["cow"] = 0
        cases.append(("wrong half-page transfer", "share", events))

        events = build_trace("share")
        event = next(e for e in events if e["rid"] == 11 and e["event"] == "bind")
        event["pages"] = "1010,1011"
        cases.append(("different allocations", "share", events))

        events = build_trace("share")
        for event in events:
            if event["event"] == "bind" and event["rid"] >= 101:
                event["readers"] = min(event["readers"], 3)
        cases.append(("reader accounting", "share", events))

        events = build_trace("share")
        event = next(e for e in events if e["rid"] == 10 and e["event"] == "bind")
        event["pages"] = "100,100"
        cases.append(("duplicate within a slot", "share", events))

        events = build_trace("copy")
        event = next(e for e in events if e["rid"] == 11 and e["event"] == "bind")
        event["aliases"] = 1
        cases.append(("wrong alias count", "copy", events))

        for field, value, reason in [
            ("rid", 11, "wrong owner or lease"),
            ("serial", 100, "wrong owner or lease"),
            ("event", "release", "release without binding"),
            ("event", "save", "save without binding"),
            ("event", "cancel", "unexpected lifecycle event"),
            ("slot", 4, "unexpected worker"),
        ]:
            events = build_trace("share")
            events[1][field] = value
            cases.append((reason, "share", events))

        events = build_trace("copy")
        events[3]["slot"] = 0
        cases.append(("occupied slot", "copy", events))

        events = build_trace("copy")
        events[3]["rid"] = 10
        cases.append(("duplicate live RID", "copy", events))

        events = build_trace("share")
        release = next(e for e in events if e["event"] == "release" and e["rid"] == 10)
        release["rid"] = 11
        cases.append(("wrong owner or lease", "share", events))

        for message, mode, events in cases:
            with self.subTest(message=message), self.assertRaisesRegex(
                AssertionError, message
            ):
                trace(render(events), mode)


if __name__ == "__main__":
    unittest.main()
