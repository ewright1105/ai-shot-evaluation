import heapq
import sys

import numpy as np

from features import FEATURE_NAMES
from label import STAGES
from preprocess import PROCESSED_DIR
from train import MODELS, load_dataset

def load_features(shot_id):
    return np.load(PROCESSED_DIR / f"{shot_id}_features.npz")["features"]

# match pro frames to user frames via UCS
def ucs_align(user, pro):
    mean = pro.mean(axis=0)
    std = pro.std(axis=0)
    user = (user - mean) / std
    pro = (pro - mean) / std

    # state (i, j) = user frame i matched with pro frame j
    goal = (len(user) - 1, len(pro) - 1)
    frontier = [(0, (0, 0))]
    cost_so_far = {(0, 0): 0}
    came_from = {(0, 0): None}

    while frontier:
        cost, (i, j) = heapq.heappop(frontier)
        if (i, j) == goal:
            break
        for next_state in [(i + 1, j), (i, j + 1), (i + 1, j + 1)]:
            a, b = next_state
            if a >= len(user) or b >= len(pro):
                continue
            new_cost = cost + np.linalg.norm(user[a] - pro[b])
            if next_state not in cost_so_far or new_cost < cost_so_far[next_state]:
                cost_so_far[next_state] = new_cost
                came_from[next_state] = (i, j)
                heapq.heappush(frontier, (new_cost, next_state))

    path = []
    state = goal
    while state is not None:
        path.append(state)
        state = came_from[state]
    return path[::-1]


def predict_stages(user_id, user):
    # train on every labeled shot except the user's, so the model has never seen it
    X, y, groups = load_dataset()
    model = MODELS["random_forest"]
    model.fit(X[groups != user_id], y[groups != user_id])
    return model.predict(user)


def grade(user, pro, path):
    scores = []
    for col in range(len(FEATURE_NAMES)):
        diffs = [abs(user[i, col] - pro[j, col]) for i, j in path]
        pro_range = pro[:, col].max() - pro[:, col].min()
        scores.append(max(0, 100 * (1 - np.mean(diffs) / pro_range)))
    return np.mean(scores)


def main():
    user_id, pro_id = sys.argv[1], sys.argv[2]
    user = load_features(user_id)
    pro = load_features(pro_id)

    stages = predict_stages(user_id, user)
    path = ucs_align(user, pro)

    print(f"{user_id} vs {pro_id}")
    for stage in STAGES:
        stage_path = [(i, j) for i, j in path if stages[i] == stage]
        if stage_path:
            print(f"  {stage}: {grade(user, pro, stage_path):.0f}")
    print(f"  overall: {grade(user, pro, path):.0f}")


if __name__ == "__main__":
    main()
