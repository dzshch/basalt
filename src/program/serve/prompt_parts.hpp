// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint (header-only, no GPU).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The last complete part of a stopped prompt. The session may have advanced past it, so its running state
/// must be mounted before its tokens can become a live conversation again.
template <class Checkpoint>
const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if (!c.ids.empty() && (best == nullptr || c.ids.size() > best->ids.size())) best = &c;
    return best;
}

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
/// A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS),
/// opens the first turn and is no boundary.  A turn token that opens the user turn only ends the system prompt there.
/// `system_role` (-1: none): a boundary that opens another system turn does not end the system prompt, so a run of
/// leading system turns (Qwen4's reasoning-effort turn before the client's own system prompt) is one system prompt and
/// the root sits at the end of the last of them.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens, int64_t system_role = -1) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    const int64_t from = reply_role >= 0 && ids.size() > 1 && ids[1] == turn_token ? 2 : 1;
    for (int64_t i = from; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            if (system_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == system_role) continue;
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// The start of the prompt's last turn before the new reply's header: the turn token that opens it, past `above`; -1 for
/// none.  The last boundary is the reply's header when its role is `reply_role`, and the one before it is taken then.
/// `reply_role` -1: no boundary is known as the reply's header, so the last boundary is taken.
inline int64_t last_turn_start(const std::vector<int64_t>& ids, int64_t above, int64_t turn_token, int64_t reply_role) {
    if (turn_token < 0) return -1;
    bool header_seen = false;
    for (int64_t i = (int64_t) ids.size() - 2; i > above; --i) {
        if (ids[(size_t) i] != turn_token) continue;
        const bool reply = reply_role >= 0 && ids[(size_t) i + 1] == reply_role;
        if (!reply || header_seen) return i;
        header_seen = true;
    }
    return -1;
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the ones on the conversation's path, at most
/// `most` (at least 2): its shortest (the system prompt, which other requests may share) and its longest ones (its next
/// turn, and the turn boundaries before it).  Includes a checkpoint whose length equals `live.size()`, which is where
/// `in_slot` admissions leave `live` when the turn checkpoint sits at `n - 1` before any decode step runs.
/// The ones between the shortest and the longest are what a client that rewrites its recent turns continues from, as it
/// would from the solo session's chain: notes it moves to the end of a request (the start of that request's last turn,
/// last_turn_start), or the thinking of an answer's tool steps it drops once the next turn comes (where the answer
/// started).  With more on the path than `most`, the shortest and the longest come first, then the ones where the
/// conversation's latest answer starts (`answer_start`), then the other longest ones.
/// Moved, not copied: a checkpoint is the model's whole running state, and the admission waits for its copy.  `out`
/// gets them shortest first: a chain's root is its first checkpoint (conv_cache::eviction_victim, pool_victim).
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out, size_t most = 2) {
    std::vector<size_t> on;   // the checkpoints on the conversation's path
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data()))
            on.push_back(i);
    }
    if (on.empty()) return;
    const auto shorter = [&](size_t a, size_t b) { return checks[a].ids.size() < checks[b].ids.size(); };
    std::stable_sort(on.begin(), on.end(), shorter);
    most = std::max<size_t>(most, 2);
    std::vector<size_t> take{on.front()};
    if (on.size() > 1) take.push_back(on.back());   // the shortest and the longest, as always
    const auto taken = [&](size_t i) { return std::find(take.begin(), take.end(), i) != take.end(); };
    for (size_t k = on.size() - 1; k-- > 1 && take.size() < most;)   // then where the latest answer starts
        if (checks[on[k]].answer_start) take.push_back(on[k]);
    for (size_t k = on.size() - 1; k-- > 1 && take.size() < most;)   // then the other longest ones
        if (!taken(on[k])) take.push_back(on[k]);
    std::stable_sort(take.begin(), take.end(), shorter);
    for (const size_t i : take) out.push_back(std::move(checks[i]));
    std::sort(take.begin(), take.end());
    for (auto it = take.rbegin(); it != take.rend(); ++it)   // the later ones first: the earlier stay put
        checks.erase(checks.begin() + (std::ptrdiff_t) *it);
}

/// Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there.
template <class Checkpoint, class IdsEqual>
void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

/// Moves checkpoints from `src` that are valid prefixes of (`live`, `live_imgs`) into `dst`, skipping duplicates,
/// and clears `src`. Used when slot 0 is parked so middle turn checkpoints kept in the solo chain travel with the
/// parked conversation and never outlive slot 0's KV cells as stale checkpoints.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
void merge_prefix_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst,
                              const std::vector<int32_t>& live, const std::vector<ImgKey>& live_imgs,
                              ImgsBelow imgs_below, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        if (c.ids.empty() || c.ids.size() > live.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), live.data())) continue;
        if (c.imgs != imgs_below(live_imgs, (int64_t) c.ids.size())) continue;
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

}  // namespace basalt::program::serve
