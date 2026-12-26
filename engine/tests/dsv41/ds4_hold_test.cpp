// Pure-CPU unit tests for strata::ds4::parse_hold_spec and strata::ds4::HoldState.
#include "ds4_hold.hpp"

#include <cstdio>
#include <cstdlib>

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    using strata::ds4::HoldState;
    using strata::ds4::parse_hold_spec;

    // 1. parse_hold_spec valid & invalid inputs
    {
        long long n = -1;
        int id = -1;
        check(parse_hold_spec("332:262", n, id) && n == 332 && id == 262, "valid hold spec");
        check(parse_hold_spec("1:0", n, id) && n == 1 && id == 0, "minimum valid hold spec");

        n = 99;
        id = 77;
        check(!parse_hold_spec("", n, id), "empty");
        check(!parse_hold_spec("332", n, id), "missing colon");
        check(!parse_hold_spec(":262", n, id), "empty count");
        check(!parse_hold_spec("332:", n, id), "empty token id");
        check(!parse_hold_spec("0:262", n, id), "zero count rejected");
        check(!parse_hold_spec("-5:262", n, id), "negative count rejected");
        check(!parse_hold_spec("10:-1", n, id), "negative id rejected");
        check(!parse_hold_spec("10:2147483648", n, id), "id > INT_MAX rejected");
        check(!parse_hold_spec("10a:262", n, id), "trailing junk in count");
        check(!parse_hold_spec("10:262b", n, id), "trailing junk in id");
        check(n == 99 && id == 77, "failed parses must leave outputs untouched");
    }

    // 2. Inactive state passes room through and never triggers hold
    {
        HoldState h;
        check(!h.active, "default inactive");
        check(h.clamp_room(8, 1) == 8, "inactive clamp passthrough");
        check(!h.on_emit(42), "inactive on_emit false");
        h.init(0, 262, 5);
        check(!h.active && h.brake == 0, "zero hold_n stays inactive");
        h.init(10, -1, 5);
        check(!h.active && h.brake == 0, "negative hold_end stays inactive");
    }

    // 3. Hard budget without brake: clamps to remaining budget and stops cleanly at hold_n
    {
        HoldState h;
        h.init(5, 262, 0);
        check(h.active && h.rem == 5 && h.brake == 0, "init hard budget");
        check(!h.on_emit(10), "tok 1");
        check(h.clamp_room(8, 1) == 4, "clamp to rem=4");
        check(!h.on_emit(11), "tok 2");
        check(!h.on_emit(12), "tok 3");
        check(!h.on_emit(13), "tok 4");
        check(h.clamp_room(8, 4) == 1, "last token before hold must clamp to 1");
        check(h.on_emit(14), "tok 5 triggers finish=hold");
        check(!h.active, "deactivated after hold trigger");
        check(!h.on_emit(15), "subsequent calls do not re-trigger");
    }

    // 4. Soft-landing brake: full burst until brake, clamps onto brake, exact 1-tok steps after brake
    {
        HoldState h;
        h.init(10, 262, 6);
        check(!h.on_emit(1), "tok 1");
        check(h.clamp_room(8, 1) == 5, "clamp to brake - produced = 5");
        check(!h.on_emit(2), "tok 2");
        check(!h.on_emit(3), "tok 3");
        check(!h.on_emit(4), "tok 4");
        check(h.clamp_room(8, 4) == 2, "clamp onto brake boundary");
        check(!h.on_emit(5), "tok 5");
        check(h.clamp_room(8, 5) == 1, "1 token left before brake");
        check(!h.on_emit(6), "tok 6 reaches brake");
        check(h.clamp_room(8, 6) == 1, "at brake -> 1-token step");
        check(!h.on_emit(7), "tok 7 past brake");
        check(h.clamp_room(8, 7) == 1, "past brake -> 1-token step");
        check(h.clamp_room(1, 7) == 1, "base_room==1 preserved");
        check(h.clamp_room(0, 7) == 0, "base_room==0 preserved");
    }

    // 5. Natural </think> clears hold and brake immediately
    {
        HoldState h;
        h.init(20, 262, 5);
        for (int i = 1; i <= 6; ++i) {
            check(!h.on_emit(100 + i), "reasoning token");
        }
        check(h.clamp_room(8, 6) == 1, "braked while reasoning");
        check(!h.on_emit(262), "closing </think> must not trigger hold");
        check(!h.active && h.rem == 0 && h.brake == 0, "hold and brake cleared");
        check(h.clamp_room(8, 7) == 8, "full speculative burst resumes immediately");
    }

    std::printf("ds4_hold_test: ALL CHECKS PASSED\n");
    return 0;
}
