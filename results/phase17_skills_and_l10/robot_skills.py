import math


def wrist_pixel_to_xy_delta(u, v, z_cm, img_size=512, fov_scale=1.0):
    half = img_size / 2.0
    dx = fov_scale * z_cm * (half - v) / half
    dy = fov_scale * z_cm * (u - half) / half
    return {"dx": dx, "dy": dy}


def plan_approach_and_descend(dx, dy, dz_total, safe_stop_z=8.0, cur_z=25.0):
    # Compute clamped descent
    if cur_z <= safe_stop_z:
        actual_dz = 0.0
    elif dz_total < 0.0:
        actual_dz = max(dz_total, safe_stop_z - cur_z)
    else:
        actual_dz = 0.0

    actions = []
    horiz_dist = math.hypot(dx, dy)

    if horiz_dist > 15.0 and actual_dz != 0.0:
        # Split horizontal into 2 steps + 1 descent = 3 actions
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
        actions.append({
            "arm": {"x": 0.0, "y": 0.0, "z": actual_dz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
    elif horiz_dist > 15.0:
        # Split horizontal into 2 steps, no descent
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
    elif actual_dz != 0.0:
        # Single horizontal + descent
        actions.append({
            "arm": {"x": dx, "y": dy, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
        actions.append({
            "arm": {"x": 0.0, "y": 0.0, "z": actual_dz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
    else:
        # Horizontal only (or no-op)
        actions.append({
            "arm": {"x": dx, "y": dy, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })

    return actions


def plan_lift_and_transport(dx, dy, lift_z=15.0):
    lift = abs(lift_z)
    actions = []

    # Step 1: Lift vertically
    actions.append({
        "arm": {"x": 0.0, "y": 0.0, "z": lift, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 0.0}
    })

    # Step 2 (or 2+3): Transport horizontally
    horiz_dist = math.hypot(dx, dy)
    if horiz_dist > 25.0:
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
        actions.append({
            "arm": {"x": dx / 2.0, "y": dy / 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })
    else:
        actions.append({
            "arm": {"x": dx, "y": dy, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 0.0}
        })

    return actions


def align_wrist_pixel(u, v, z_cm, dz=0.0, img_size=512, fov_scale=1.0):
    delta = wrist_pixel_to_xy_delta(u, v, z_cm, img_size=img_size, fov_scale=fov_scale)
    return [{
        "arm": {"x": delta["dx"], "y": delta["dy"], "z": dz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 0.0}
    }]
