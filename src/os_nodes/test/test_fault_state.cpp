#include <gtest/gtest.h>

#include "os_nodes/health_monitor_node.hpp"

TEST(FaultState, DebouncesFaultAndRecovery) {  // REQ-SAFE-04: no flicker on single bad frames
  os_nodes::FaultState s(2, 3);
  EXPECT_FALSE(s.update("blur"));  // one bad frame: not yet
  EXPECT_FALSE(s.update(""));      // interrupted
  EXPECT_FALSE(s.update("blur"));
  EXPECT_TRUE(s.update("blur"));   // two in a row: fault
  EXPECT_TRUE(s.faulty());
  EXPECT_EQ(s.reason(), "blur");
  EXPECT_FALSE(s.update(""));
  EXPECT_FALSE(s.update(""));
  EXPECT_TRUE(s.update(""));       // three good frames: recovered
  EXPECT_FALSE(s.faulty());
}

TEST(FaultState, DifferentReasonsDoNotAddUp) {
  os_nodes::FaultState s(2, 3);
  EXPECT_FALSE(s.update("blur"));
  EXPECT_FALSE(s.update("frozen"));  // a different cause restarts the count
  EXPECT_TRUE(s.update("frozen"));
}

TEST(FaultState, ForcedFaultIsImmediate) {
  os_nodes::FaultState s(5, 3);
  EXPECT_TRUE(s.force_fault("stale"));
  EXPECT_FALSE(s.force_fault("stale"));  // no repeated change
  EXPECT_TRUE(s.faulty());
}
