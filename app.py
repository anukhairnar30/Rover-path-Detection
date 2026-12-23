import heapq
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import ListedColormap
from terrain import generate_terrain, extract_features

st.set_page_config(page_title="Rover Terrain Classifier", page_icon="🌙", layout="wide")
model = st.cache_resource(joblib.load)("model.joblib")

def find_path(grid, start, goal):
    queue, seen = [(0, start, [start])], set()
    while queue:
        cost, (i, j), path = heapq.heappop(queue)
        if (i, j) == goal:
            return path
        if (i, j) in seen:
            continue
        seen.add((i, j))
        for a, b in [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]:
            if 0 <= a < 32 and 0 <= b < 32 and grid[a, b] != 2:
                heapq.heappush(queue, (cost + (1 if grid[a, b] == 0 else 5), (a, b), path + [(a, b)]))
    return None

with st.sidebar:
    st.header("⚙️ Controls")
    seed = st.number_input("Map number", 30, 999, 200)
    show_route = st.toggle("Show rover route", True)
    opacity = st.slider("Colour strength", 0.1, 0.9, 0.5)
    st.markdown("🟢 **Safe**  \n🟡 **Hazardous**  \n🔴 **Unsuitable**")

st.title("🌙 Lunar Rover Terrain Classifier")
st.caption("Random Forest predictions on simulated terrain")

h = generate_terrain(seed)
grid = model.predict(extract_features(h)).reshape(32, 32)

for col, k, name in zip(st.columns(3), range(3), ["🟢 Safe", "🟡 Hazardous", "🔴 Unsuitable"]):
    with col.container(border=True):
        st.metric(name, f"{(grid == k).mean():.1%}")

left, right = st.columns(2)
for col, title, overlay in [(left, "Terrain height map", False), (right, "Model prediction", True)]:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(h, cmap="gray")
    if overlay:
        ax.imshow(grid, cmap=ListedColormap(["#2ecc71", "#f1c40f", "#e74c3c"]),
                  vmin=0, vmax=2, alpha=opacity, extent=(0, 256, 256, 0))
        if show_route:
            cells = [(i, j) for i in range(32) for j in range(32) if grid[i, j] != 2]
            path = find_path(grid, cells[0], cells[-1]) if cells else None
            if path:
                x = [j*8+4 for i, j in path]
                y = [i*8+4 for i, j in path]
                ax.plot(x, y, color="#00e5ff", lw=3)
                ax.scatter([x[0], x[-1]], [y[0], y[-1]], c=["white", "#00e5ff"], s=90, zorder=3)
            else:
                col.warning("No route found.")
    ax.axis("off")
    col.subheader(title)
    col.pyplot(fig)
    plt.close(fig)

with st.expander("ℹ️ How does it work?"):
    st.write("The map is split into 2 m × 2 m regions. For each one, the model uses slope, "
             "roughness, maximum step and relief to predict a class. The route avoids red "
             "regions; the white dot is the start and the blue dot is the goal.")