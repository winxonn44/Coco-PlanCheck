# The checker's decision for one set of paths. The header is copied from the paths.
int8 STOP=-1
uint8 KEPT_TOP=0        # the top path passed
uint8 PLANNED_STOP=1    # the policy itself plans to stop; kept
uint8 SWITCHED=2        # the top path failed, another one passed
uint8 NO_SAFE_PATH=3    # stop: none passed
uint8 NO_MASK=4         # stop: no mask arrived for these paths in time
uint8 BAD_INPUT=5       # stop: the mask or the paths were malformed

std_msgs/Header header
int8 index              # which path to drive, or STOP
uint8 reason
float64[] margins       # metres of room per path; negative is off, NaN is too little seen
nav_msgs/Path path      # the path to drive; empty on STOP
float32 check_ms        # time spent checking
