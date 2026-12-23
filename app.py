import heapq
import streamlit as st, joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from terrain import generate_terrain, extract_features

model = joblib.load("model.joblib")
st.title("Rover Terrain Classifier")
seed = st.number_input("Map number", 100, 999, 200)   # not used in training

h = generate_terrain(seed)
grid = model.predict(extract_features(h)).reshape(32, 32)

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(h, cmap="gray")
ax[0].set_title("Terrain")
ax[1].imshow(h, cmap="gray")
ax[1].imshow(grid, cmap=ListedColormap(["green", "yellow", "red"]),
             vmin=0, vmax=2, alpha=0.5, extent=(0, 256, 256, 0))
ax[1].set_title("Prediction")
def find_path(grid, start, goal):              # Dijkstra's algorithm
    queue, seen = [(0, start, [start])], set()
    while queue:
        cost, (i, j), path = heapq.heappop(queue)
        if (i, j) == goal:
            return path
        if (i, j) in seen:
            continue
        seen.add((i, j))
        for a, b in [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]:
            if 0 <= a < 32 and 0 <= b < 32 and grid[a, b] != 2:   # skip red
                step = 1 if grid[a, b] == 0 else 5                # yellow costs more
                heapq.heappush(queue, (cost + step, (a, b), path + [(a, b)]))
    return None

cells = [(i, j) for i in range(32) for j in range(32) if grid[i, j] != 2]
path = find_path(grid, cells[0], cells[-1])
if path:
    ax[1].plot([j*8+4 for i, j in path], [i*8+4 for i, j in path], color="blue", lw=2)
else:
    st.warning("No route found.")
st.pyplot(fig)
st.write("Green = Safe, Yellow = Hazardous, Red = Unsuitable")