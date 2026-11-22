// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root, and where the last turn
// before the reply's header starts (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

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
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int main() {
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
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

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
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
