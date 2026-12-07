// The per-request summary line carries queue and prefill apart and the caller's X-Request-Id, so a
// client (familiar) attributes its seconds per call. Before: ttft and cached only, client id on
// /v1/chat/completions' entry line only.
#include <gtest/gtest.h>
#include "request_timing_log.h"  // tools/imp-server/request_timing_log.h

using imp_server::request_timing_fields;

TEST(RequestTimingLog, SplitsQueueAndPrefillAndCarriesTheClientId) {
    EXPECT_EQ(request_timing_fields(343.8, 12.5, 0, "run7/review/3"),
              "ttft=343.8 ms, queue=12.5 ms, prefill=331.3 ms, cached=0, client_id=run7/review/3");
}

TEST(RequestTimingLog, UnmeasuredFieldsDropOut) {
    EXPECT_EQ(request_timing_fields(27.3, -1.0, 9705, ""), "ttft=27.3 ms, cached=9705");
    EXPECT_EQ(request_timing_fields(-1.0, -1.0, 0, ""), "cached=0") << "no token generated";
    EXPECT_EQ(request_timing_fields(5.0, 9.0, 0, ""), "ttft=5.0 ms, queue=9.0 ms, cached=0")
        << "queue past ttft (clock skew) prints no negative prefill";
}
