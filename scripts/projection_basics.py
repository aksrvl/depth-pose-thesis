import matplotlib.pyplot as plt

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
F_X = F_Y = 500
C_X = 320
C_Y = 240

INTRINSICS_K = [[F_X, 0, C_X],
                [0, F_Y, C_Y], 
                [0, 0, 1]
                ]
dots = {
        "A": [0,0,2],
        "B": [0.5, 0, 2],
        "C": [0, 0.5, 2],
        "D": [0.5, 0, 4],
        "E": [2, 0, 2],
        "F": [0, 0, -2]
    }

fig, ax = plt.subplots(figsize=(8, 6))

for key, value in dots.items():
    x = value[0]
    y = value[1]
    z = value[2]
    in_frame = False
    if z <= 0:
        continue
    u = F_X * (x/z) + C_X
    v = F_Y * (y/z) + C_Y
    if u >= 0 and u < 640 and v >= 0 and v < 480:
        in_frame = True

    restored_z = 4 if key == "B" else z

    new_x = (u - C_X) / F_X * restored_z -0.2
    new_y = (v - C_Y) / F_Y * restored_z

    u_new = F_X * (new_x/restored_z) + C_X
    v_new = F_Y * (new_y/restored_z) + C_Y
    
    print(key, f"First 2D ({u}, {v}), Second 2D ({u_new}, {v_new}), in frame ={in_frame}, Restored coords X={new_x}, Y={new_y}, Z={restored_z}; old coords X = {x}, Y={y}, Z={z}")
    ax.scatter(u, v)
    ax.annotate(key, (u, v), xytext=(6, 6), textcoords="offset points")

ax.set_xlim(0, IMAGE_WIDTH)
ax.set_ylim(IMAGE_HEIGHT, 0)
ax.set_aspect("equal")

ax.set_xlabel("u (pixels)")
ax.set_ylabel("v (pixels)")
ax.set_title("3D points projected onto the image")
ax.grid(True)

plt.show()
