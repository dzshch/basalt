// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root, and where the last turn
// before the reply's header starts (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::serve::last_turn_start;
using basalt::program::serve::root_boundary;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5, kBos = 7;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int run_prompt_parts_test() {
    // Qwen: the turn token opens every turn, the reply's too
    std::vector<int64_t> chat;
    turn(chat, kSystem, 3000);
    const int64_t user_at = (int64_t) chat.size();
    turn(chat, kUser, 500);
    const int64_t reply_at = (int64_t) chat.size();
    turn(chat, kReply, 4);
    const int64_t n = (int64_t) chat.size();
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read from the last token");
    check(root_boundary(chat, reply_at, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read to the reply header");
    check(root_boundary(chat, n - 1, kTurn, kReply, 4096) == -1, "a system prompt shorter than the minimum: no root");

    // Qwen4: a short reasoning-effort system turn before the client's own system prompt
    std::vector<int64_t> effort;
    turn(effort, kSystem, 12);
    turn(effort, kSystem, 3000);
    const int64_t effort_user_at = (int64_t) effort.size();
    turn(effort, kUser, 500);
    turn(effort, kReply, 4);
    const int64_t en = (int64_t) effort.size();
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048) == -1,
          "leading system turns, no system role known: the first boundary is too early, no root");
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048, kSystem) == effort_user_at,
          "leading system turns: the root at the end of the last of them");
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048, kSystem) == user_at,
          "one system turn with the system role known: the root at its end as before");
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

    // Gemma 4 and ERNIE-5.5: a token opens the prompt (a BOS), then the turn token opens every turn
    std::vector<int64_t> gemma{kBos};
    turn(gemma, kSystem, 3000);
    const int64_t gemma_user_at = (int64_t) gemma.size();
    turn(gemma, kUser, 500);
    turn(gemma, kReply, 4);
    check(root_boundary(gemma, (int64_t) gemma.size() - 1, kTurn, kReply, 2048) == gemma_user_at,
          "a BOS before the system turn: the root at the system prompt's end");
    std::vector<int64_t> gemma_lone{kBos};
    turn(gemma_lone, kUser, 5000);
    turn(gemma_lone, kReply, 4);
    check(root_boundary(gemma_lone, (int64_t) gemma_lone.size() - 1, kTurn, kReply, 2048) == -1,
          "a BOS and no system turn: the reply's header is no root");

    // DeepSeek: the turn token opens the user's turn only, so a first chat's root is the system prompt's end
    std::vector<int64_t> ds(3000, kText);
    ds.push_back(kTurn);
    ds.insert(ds.end(), 400, kText);
    ds.push_back(kReply);
    check(root_boundary(ds, (int64_t) ds.size() - 1, kTurn, -1, 2048) == 3000, "a user-turn token: the root at the system prompt's end");

    // Qwen: a chat whose last turn before the reply's header is a turn of notes, with the user role's token in its text
    std::vector<int64_t> notes;
    turn(notes, kSystem, 3000);
    turn(notes, kUser, 500);
    const int64_t notes_at = (int64_t) notes.size();
    turn(notes, kUser, 200);
    notes.insert(notes.end() - 100, {kUser, kReply, kUser});
    turn(notes, kReply, 4);
    check(last_turn_start(notes, 0, kTurn, kReply) == notes_at, "the last turn's start: before the reply's header, role tokens in its text skipped");
    check(last_turn_start(notes, notes_at, kTurn, kReply) == -1, "the last turn's start at or before `above`: none");
    check(last_turn_start(notes, 0, -1, kReply) == -1, "no turn token: none");

    std::vector<int64_t> open = notes;   // a prompt that ends inside the last turn, with no reply's header
    open.resize((size_t) notes_at + 50);
    check(last_turn_start(open, 0, kTurn, kReply) == notes_at, "no reply's header: the last turn's start");

    // DeepSeek: the turn token opens the user's turn only, so the last one is the start of the last turn
    check(last_turn_start(ds, 0, kTurn, -1) == 3000, "a user-turn token: the last one is the last turn's start");

    std::vector<int64_t> ds_bos{kBos, kTurn};   // a BOS, an empty system prompt, then two user turns
    ds_bos.insert(ds_bos.end(), 5000, kText);
    ds_bos.push_back(kTurn);
    ds_bos.insert(ds_bos.end(), 400, kText);
    check(root_boundary(ds_bos, (int64_t) ds_bos.size() - 1, kTurn, -1, 2048) == -1,
          "a BOS and a user-turn token at 1: an empty system prompt, no root");

    // Batch-slot checkpoint admission: an in_slot admission leaves live at n - 1 (no decode step yet), which equals
    // the turn checkpoint taken at n - 1; the slot must keep that checkpoint so a later thinking-budget wrap-up matches.
    struct FakeCk {
        std::vector<int32_t> ids;
        std::vector<int32_t> imgs;
        bool answer_start = false;
        uint64_t used = 0;
    };
    auto eq = [](const int32_t* a, size_t n_ids, const int32_t* b) {
        return std::equal(a, a + n_ids, b);
    };
    {
        std::vector<FakeCk> checks;
        check(basalt::program::serve::stopped_prompt_checkpoint(checks) == nullptr,
              "a stop before any completed part offers no prefix to cache");
        checks = {{{1, 2, 3, 4}, {7}}, {{1, 2}, {}}, {{}, {}}};
        const FakeCk* ck = basalt::program::serve::stopped_prompt_checkpoint(checks);
        check(ck == &checks[0] && ck->imgs == std::vector<int32_t>{7},
              "a stopped prompt keeps its longest completed part and its image identity, regardless of checkpoint order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},
            {{1, 2, 3, 4, 5}, {}},        // turn checkpoint at live.size() == n - 1
            {{1, 2, 3, 4, 5, 6}, {}},     // longer than live: ignored
            {{1, 9, 3}, {}},              // different branch: ignored
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 2 && kept[1].ids.size() == 5,
              "in_slot admission keeps both root and turn checkpoint at live.size()");
        check(checks.size() == 2 && checks[0].ids.size() == 6 && checks[1].ids.size() == 3,
              "the kept checkpoints leave the chain (moved, not copied); the others stay in order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3, 4, 5}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 1 && kept[0].ids.size() == 5,
              "single turn checkpoint at live.size() is kept once without root duplication");
        check(checks.empty(), "a lone kept checkpoint leaves the chain once");
    }
    {
        // A client that sends its notes again at the end of a request when they change, and leaves them where they are
        // when they do not.  Tokens: S the system prompt, U1/U2 the user's turns, P1 the notes, A1 a reply, H the reply's
        // header.  The request after the notes stayed (S U1 P1 A1 U2 H) is admitted with the chain its slot kept and its
        // own two checkpoints; the next request, the notes changed, drops P1 from where it was (S U1 A1 U2 A2 U3 P2 H).
        constexpr int32_t S = 10, U1 = 11, P1 = 12, A1 = 13, U2 = 14, A2 = 15, U3 = 16, P2 = 17, H = 18;
        const std::vector<int32_t> live = {S, U1, P1, A1, U2, H};
        const std::vector<int32_t> next = {S, U1, A1, U2, A2, U3, P2, H};
        std::vector<FakeCk> checks = {
            {{S}, {}},                     // the root
            {{S, U1}, {}},                 // the earlier request's last turn: the notes P1 start here
            {{S, U1, P1}, {}},             // the earlier request's turn checkpoint (its reply's header)
            {{S, U1, P1, A1}, {}},         // this request's last turn: U2 starts here
            {{S, U1, P1, A1, U2}, {}},     // this request's turn checkpoint
            {{S, 99}, {}},                 // another conversation: ignored
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 6);
        check(kept.size() == 5 && kept[0].ids.size() == 1 && kept[1].ids.size() == 2 && kept[4].ids.size() == 5,
              "a chain of --prompt-cache: every checkpoint on the path, shortest first");
        check(checks.size() == 1 && checks[0].ids == std::vector<int32_t>({S, 99}), "the kept ones leave the chain, the others stay");
        size_t resume = 0;
        for (const FakeCk& c : kept)
            if (c.ids.size() <= next.size() && eq(c.ids.data(), c.ids.size(), next.data())) resume = std::max(resume, c.ids.size());
        check(resume == 2, "the next request, the notes moved from an earlier turn: it continues from where they started");

        // the same admission as before (two): the start of the notes is gone, and the next request reads from the root
        checks = {{{S}, {}}, {{S, U1}, {}}, {{S, U1, P1}, {}}, {{S, U1, P1, A1}, {}}, {{S, U1, P1, A1, U2}, {}}};
        kept.clear();
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 1 && kept[1].ids.size() == 5,
              "the default of two: the root and the longest only");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<FakeCk> checks;
        for (size_t len = 8; len >= 1; --len)   // longest first: the kept ones come out shortest first regardless
            checks.push_back({std::vector<int32_t>(live.begin(), live.begin() + (std::ptrdiff_t) len), {}});
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 4);
        check(kept.size() == 4 && kept[0].ids.size() == 1 && kept[1].ids.size() == 6 && kept[2].ids.size() == 7 &&
                  kept[3].ids.size() == 8,
              "more on the path than `most`: the root and the longest");
        check(checks.size() == 4 && checks[0].ids.size() == 5 && checks[3].ids.size() == 2,
              "the ones past `most` stay in the chain, in order");
        checks = {{{1, 2}, {}}, {{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        kept.clear();
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 1);
        check(kept.size() == 2 && kept[0].ids.size() == 2 && kept[1].ids.size() == 4, "`most` below two: two, as before");
    }
    {
        // more on the path than `most`: the shortest and the longest, then where the latest answer starts, then the rest
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<FakeCk> checks;
        for (size_t len = 1; len <= 8; ++len)
            checks.push_back({std::vector<int32_t>(live.begin(), live.begin() + (std::ptrdiff_t) len), {}, len == 3 || len == 4});
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 5);
        std::vector<size_t> lens;
        for (const FakeCk& c : kept) lens.push_back(c.ids.size());
        check(lens == std::vector<size_t>({1, 3, 4, 7, 8}), "answer_start: kept before the other longest ones, shortest first");
    }
    {
        // An answer of ten tool steps through the request chain (Runtime::keep_check: --prompt-cache 6, the root pinned,
        // the least recently used leaving).  The request that starts it marks where it started; each step continues the
        // conversation as left, marks those used again, then takes its own two.  The next turn drops every step's
        // thinking and continues from where the answer started.
        const auto run = [&](bool mark) {
            const int64_t cap = 6;
            uint64_t clock = 0;
            std::vector<FakeCk> chain;
            const auto keep = [&](size_t len, bool answer) {
                FakeCk c{std::vector<int32_t>(len, 1), {}, answer, ++clock};
                chain.push_back(std::move(c));
                while ((int64_t) chain.size() > cap) {
                    std::vector<uint64_t> stamps;
                    for (const FakeCk& k : chain) stamps.push_back(k.used);
                    chain.erase(chain.begin() + (std::ptrdiff_t) basalt::program::conv_cache::eviction_victim(stamps.data(),
                                                                                                         stamps.size(), cap));
                }
            };
            keep(100, mark);              // the root, the checkpoint the answer's first request continues from
            keep(200, mark);              // the start of its last turn (the user's message, or notes after it)
            keep(210, mark);              // the reply's header: the first step's thinking starts past it
            for (int step = 2; step <= 10; ++step) {
                if (mark)
                    for (FakeCk& c : chain)
                        if (c.answer_start) c.used = ++clock;
                keep(210 + 50 * (size_t) step, false);       // the tool's result: the start of this step's last turn
                keep(210 + 50 * (size_t) step + 10, false);  // this step's reply header
            }
            bool found = false;
            for (const FakeCk& c : chain) found = found || c.ids.size() == 210;
            return found;
        };
        check(run(true), "ten tool steps: the next turn still finds where the answer started");
        check(!run(false), "without answer_start the steps' checkpoints push it out (the miss this prevents)");
    }
    {
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4}, {7}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(src.empty() && dst.size() == 4 && dst[2].imgs == std::vector<int32_t>{7} && dst[3].ids.size() == 5,
              "merging idle slot 0 checkpoints back skips exact duplicates and preserves distinct checkpoints");
    }
    {
        // Slot 0 parked after batch admission: middle checkpoint left behind in solo chain travels into the parked
        // slot image if it is a valid prefix, mismatched/longer checkpoints are dropped, and solo chain is emptied.
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        const std::vector<int32_t> live_imgs = {2};
        auto imgs_below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {2}}};
        std::vector<FakeCk> src = {
            {{1, 2}, {}},                   // duplicate of root in dst
            {{1, 2, 3}, {2}},               // orphaned middle checkpoint: valid prefix + matching images -> merged
            {{1, 2, 3, 4}, {}},             // wrong image identity -> dropped
            {{1, 9, 3}, {2}},               // diverged branch -> dropped
            {{1, 2, 3, 4, 5, 6}, {2}},      // past live -> dropped
        };
        basalt::program::serve::merge_prefix_checkpoints(src, dst, live, live_imgs, imgs_below, eq);
        check(src.empty() && dst.size() == 3 && dst[2].ids == std::vector<int32_t>({1, 2, 3}) && dst[2].imgs == std::vector<int32_t>{2},
              "merge_prefix_checkpoints keeps only valid unique prefixes and empties solo chain");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
