import numpy as np

# Neural rule base parameters  
RULE_DIMS = (6,3)
coeff = np.zeros(RULE_DIMS) # 6 rules (rows), 3 coeffs (column) each 

# Membership funtion constants  
MAX_DISTANCE = 500.0
MIN_RELAT = -500.0      # relative speed
MAX_RELAT = 500.0
MAX_ACCELE = 12000.0

# Learning parameter
LEARNING_RATE = 1e-3


# Input normalization
def norm_dist(distance):
    return np.clip(distance, 0, MAX_DISTANCE) / MAX_DISTANCE

def norm_speed(speed):
    return (np.clip(speed, MIN_RELAT, MAX_RELAT) + abs(MIN_RELAT)) / (abs(MIN_RELAT) + MAX_RELAT)


# Membership functions (triangular)
def distance_is_near(distance):
    n_dist = norm_dist(distance)
    if 0 <= n_dist < 0.5:
        return -2 * n_dist + 1
    return 0

def distance_is_medium(distance):
    n_dist = norm_dist(distance)
    if 0 <= n_dist < 0.5:
        return 2 * n_dist
    return -2 * n_dist + 2

def distance_is_far(distance):
    n_dist = np.clip(distance, 0, MAX_DISTANCE) / MAX_DISTANCE
    if 0 <= n_dist < 0.5:
        return 0
    return 2 * n_dist - 1

def relat_speed_is_approach(relative_speed):
    n_speed = norm_speed(relative_speed)
    return -n_speed + 1

def relat_speed_is_depart(relative_speed):
    n_speed = norm_speed(relative_speed)
    return n_speed

# Fuzzy rule base
rules = np.array([
    [distance_is_near, relat_speed_is_approach],
    [distance_is_near, relat_speed_is_depart],
    [distance_is_medium, relat_speed_is_approach],
    [distance_is_medium, relat_speed_is_depart],
    [distance_is_far, relat_speed_is_approach],
    [distance_is_far, relat_speed_is_depart],
])

def eval_weights(distance, relative_speed):
    dist_fuz_values = np.array([f(distance) for f in rules[:, 0]])
    speed_fuz_values = np.array([f(relative_speed) for f in rules[:, 1]])
    weights = dist_fuz_values * speed_fuz_values # element wise multiply
    return weights

# Neural Fuzzy System inference 
def follow_acceler_raw_x(distance, relative_speed, weights=None, weight_sum=None):
    # evaluate rule weights (IFs)
    if weights is None or weight_sum is None:
        weights = eval_weights(distance, relative_speed)
        weight_sum = np.sum(weights)

    # Prevent division by zero or extremely small weight (fuzzy value) sums
    if weight_sum < 1e-6:
        return 0.0

    # evaluate rule outputs (THENs)
    rule_outs = coeff[:, 0] + coeff[:, 1] * distance + coeff[:, 2] * relative_speed    

    # weighted average as rule output & scale range [0,1] back to [0, max_acceleration]
    weighted_rule_output_sum = np.sum(weights * rule_outs)
    return (weighted_rule_output_sum / weight_sum) * MAX_ACCELE

# Least Mean Square learning algorithm
def learn_coeffs(distance, relative_speed, target_acceler):
    """
    Updates the TSK fuzzy coefficients
    Minimizes E = (target_acceler - predicted_acceler)^2
    Gradient update rule: coeff -= LEARNING_RATE * dE/dcoeff
    Input: 
    """
    global coeff
    weights = eval_weights(distance, relative_speed)
    weight_sum = np.sum(weights)
    
    # Prevent division by zero or extremely small weight (fuzzy value) sums
    if weight_sum < 1e-6:
        return 0.0
    # Ensure training data is within vaild range
    target_acceler = np.clip(target_acceler, -MAX_ACCELE, MAX_ACCELE)

    # Normalize prediction error (range [-1,1]) to train with minimal numerical error 
    pred_acceler = follow_acceler_raw_x(distance, relative_speed, weights, weight_sum)
    error = (target_acceler - pred_acceler) / (2 * MAX_ACCELE)

    # Gradient
    gradient_scalar = -2.0 * error / weight_sum
    input_vector = np.array([1.0, distance, relative_speed])
    gradient_vec = np.tensordot(weights, input_vector, axes=0) # input vector [1, dist, speed] on weights, tensor product to (6,3)
    gradient = gradient_scalar * gradient_vec
    
    # Apply gradient descent update
    coeff -= LEARNING_RATE * gradient


