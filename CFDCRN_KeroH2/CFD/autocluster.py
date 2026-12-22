# TODO: use streamlines to define some cluster at least.
# Change clustering/flow rate code to ensure that streamlines have zero flow across them
# Might be some times useful to go perpendicular to streamlines too

# TODO: define region boundaries where we want net flow only (no recirculation)
#           => when flow really is going in one direction, ignore small fluctuations

# TODO: use criterion like from the defence I saw to determine clusters,
# starting from point and adding every point where the condition is met.
# This should be reasonably similar to the current clustering function based on points in a region,
# but instead of checking if the next point is in the region, check if it matches the condition.
