import cv2
import numpy as np
import sqlite3
import json

# =========================
# DATABASE CONNECTION
# =========================

conn = sqlite3.connect("cube_faces.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS cube_faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    face_name TEXT,
    face_data TEXT
)
""")

conn.commit()


# for clearing databse
#=====================
#cursor.execute("DELETE FROM cube_faces")
#conn.commit()

#print("Database cleared!")
#======================
# =========================
# FACE ORDER
# =========================

faces = ["U", "R", "F", "D", "L", "B"]
cube_data = {}

current_face_index = 0

# =========================
# GRID SETTINGS
# =========================

GRID_SIZE = 3
CELL_SIZE = 60

GRID_START_X = 200
GRID_START_Y = 100

# =========================
# DRAW GRID
# =========================

def draw_grid(frame):
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):

            x = GRID_START_X + j * CELL_SIZE
            y = GRID_START_Y + i * CELL_SIZE

            cv2.rectangle(
                frame,
                (x, y),
                (x + CELL_SIZE, y + CELL_SIZE),
                (0, 255, 0),
                2
            )

# =========================
# GET CELL COLORS
# =========================

def get_cell_colors(frame):

    colors = []

    for i in range(GRID_SIZE):

        row = []

        for j in range(GRID_SIZE):

            x = GRID_START_X + j * CELL_SIZE
            y = GRID_START_Y + i * CELL_SIZE

            roi = frame[y:y+CELL_SIZE, x:x+CELL_SIZE]

            avg_color = np.mean(roi, axis=(0, 1))

            row.append(avg_color)

        colors.append(row)

    return colors

# =========================
# COLOR MAPPING
# =========================

def map_color(bgr):

    hsv = cv2.cvtColor(
        np.uint8([[bgr]]),
        cv2.COLOR_BGR2HSV
    )[0][0]

    h, s, v = hsv

    if (h < 10 or h > 160) and s > 100 and v > 100:
        return 'R'

    elif 20 < h < 40 and s > 100 and v > 100:
        return 'Y'

    elif 10 < h < 25 and s > 100 and v > 100:
        return 'O'

    elif 40 < h < 80 and s > 100:
        return 'G'

    elif 90 < h < 130 and s > 100:
        return 'B'

    else:
        return 'W'

# =========================
# CONVERT FACE
# =========================

def convert_face(colors):

    face = []

    for row in colors:
        face.append([map_color(cell) for cell in row])

    return face

# =========================
# SAVE TO DATABASE
# =========================

def save_face_to_database(face_name, face_data):

    face_json = json.dumps(face_data)

    cursor.execute(
        """
        INSERT INTO cube_faces (face_name, face_data)
        VALUES (?, ?)
        """,
        (face_name, face_json)
    )

    conn.commit()

# =========================
# WEBCAM
# =========================

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    draw_grid(frame)

    cv2.putText(
        frame,
        f"Capture Face: {faces[current_face_index]}",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("Cube Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    # =========================
    # CAPTURE FACE
    # =========================

    if key == ord('c'):

        raw_colors = get_cell_colors(frame)

        captured_face = convert_face(raw_colors)

        face_name = faces[current_face_index]

        cube_data[face_name] = captured_face

        # SAVE TO DATABASE
        save_face_to_database(face_name, captured_face)

        print(f"{face_name} captured and stored!")

        print(np.array(captured_face))

    # =========================
    # NEXT FACE
    # =========================

    elif key == ord('n'):

        current_face_index += 1

        if current_face_index >= len(faces):

            print("All faces captured.")

            break

    # =========================
    # RESET FACE
    # =========================

    elif key == ord('r'):

        cube_data.pop(
            faces[current_face_index],
            None
        )

        print("Current face reset.")

    # =========================
    # QUIT
    # =========================

    elif key == ord('q'):
        break

# =========================
# CLEANUP
# =========================

cap.release()

cv2.destroyAllWindows()

conn.close()

print("\nFinal Cube Data:")
print(cube_data)