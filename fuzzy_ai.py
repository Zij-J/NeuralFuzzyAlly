import numpy as np

# Neural rule base parameters  
RULE_DIMS = (6,3)
coeff = np.zeros(RULE_DIMS) # 6 rules (rows), 3 coeffs (column) each 

# Membership functions normalization constants  
MAX_DISTANCE = 500.0
MIN_RELAT = -500.0      # relative speed
MAX_RELAT = 500.0

# Membership functions (triangular)
def distance_is_near(distance):
    norm_dist = np.clip(distance, 0, MAX_DISTANCE) / MAX_DISTANCE
    if 0 <= norm_dist < 0.5:
        return -2 * norm_dist + 1
    return 0

def distance_is_medium(distance):
    norm_dist = np.clip(distance, 0, MAX_DISTANCE) / MAX_DISTANCE
    if 0 <= norm_dist < 0.5:
        return 2 * norm_dist
    return -2 * norm_dist + 2

def distance_is_far(distance):
    norm_dist = np.clip(distance, 0, MAX_DISTANCE) / MAX_DISTANCE
    if 0 <= norm_dist < 0.5:
        return 0
    return 2 * norm_dist - 1

def relat_speed_is_approach(relative_speed):
    norm_speed = (np.clip(relative_speed, MIN_RELAT, MAX_RELAT) + abs(MIN_RELAT)) / (abs(MIN_RELAT) + MAX_RELAT)
    return -norm_speed + 1

def relat_speed_is_depart(relative_speed):
    norm_speed = (np.clip(relative_speed, MIN_RELAT, MAX_RELAT) + abs(MIN_RELAT)) / (abs(MIN_RELAT) + MAX_RELAT)
    return norm_speed

# Fuzzy rule base
rules = np.array([
    [distance_is_near, relat_speed_is_approach],
    [distance_is_near, relat_speed_is_depart],
    [distance_is_medium, relat_speed_is_approach],
    [distance_is_medium, relat_speed_is_depart],
    [distance_is_far, relat_speed_is_approach],
    [distance_is_far, relat_speed_is_depart],
])

# Neural Fuzzy System inference 
def follow_acceler_raw_x(distance, relative_speed):
    # evaluate rule weights (IFs)
    dist_activates = np.array([f(distance) for f in rules[:, 0]])
    speed_activates = np.array([f(relative_speed) for f in rules[:, 1]])
    weights = dist_activates * speed_activates # element wise multiply

    # evaluate rule outputs (THENs)
    rule_outs = coeff[:, 0] + coeff[:, 1] * distance + coeff[:, 2] * relative_speed
    
    weight_sum = np.sum(weights)
    if weight_sum == 0:
        return 0.0
    weighted_rule_output_sum = np.sum(weights * rule_outs)
    return weighted_rule_output_sum / weight_sum

