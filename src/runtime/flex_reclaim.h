#pragma once

namespace imp {

// Answer of the flex recurrent-slot reclaim hook (Scheduler::set_flex_reclaim,
// StopAndSnapshot::reclaim_flex_slots; docs/internals/MEMORY.md).
struct FlexReclaim {
    int freed = 0;  // slots decommitted by this call
    int held = 0;   // flex slots still committed (running sequences)
};

}  // namespace imp
