# How far apart two streams sit on the shared timeline, measured from the
# signals themselves: the lag that best lines up `other` with `reference`
# (cross-correlation of the de-meaned acceleration magnitude).
#
# lag_us > 0 means `other` is stamped LATE relative to `reference`: the same
# physical event carries a larger stamp in `other`. Stream ids are
# "<source>:<node>:<report>", e.g. "direct_imu:0:1" or "bear_ptp:3:1". In the
# stitcher's events mode `other` is the stream id for the running median of
# the last bumps, and "<stream id> (bump)" for a single bump's estimate.
std_msgs/Header header        # stamp = end of the analysed window
string reference
string other
float64 lag_us
float64 correlation           # peak normalised correlation, 0..1 (the median's, for a median); trust `valid`, which applies the stitcher's min_correlation and its other checks
float64 window_s
uint32 reference_samples
uint32 other_samples
bool valid
