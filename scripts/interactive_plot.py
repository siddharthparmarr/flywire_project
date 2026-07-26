import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings

warnings.filterwarnings('ignore')

print("1. Loading dataset and connectome...")
visual_df = pd.read_csv("visual_neurons_filtered.csv", low_memory=False)
connectome = pd.read_csv("../data/raw/annotated_connectome.csv", low_memory=False)

N = len(visual_df)
print(f"Loaded {N:,} neurons.")

# -------------------------------------------------------------------
# 2. Compute Synaptic Degrees (Sizing)
# -------------------------------------------------------------------
print("2. Calculating synaptic degrees...")
pre_degrees = connectome['pre_pt_root_id'].value_counts()
post_degrees = connectome['post_pt_root_id'].value_counts()

visual_df['out_degree'] = visual_df['root_id'].map(pre_degrees).fillna(0)
visual_df['in_degree'] = visual_df['root_id'].map(post_degrees).fillna(0)
visual_df['total_degree'] = visual_df['out_degree'] + visual_df['in_degree']

# Scaled display size (2px to 14px)
deg_max = visual_df['total_degree'].max() if visual_df['total_degree'].max() > 0 else 1
visual_df['display_size'] = 2.0 + 12.0 * (np.sqrt(visual_df['total_degree']) / np.sqrt(deg_max))

# Clean labels for hover card & filtering
visual_df['super_class_clean'] = visual_df['super_class'].fillna('Unclassified').str.title()
visual_df['cell_type_clean'] = visual_df['cell_type'].fillna('Unknown Type')

# Convert 3D coordinates from nanometers to micrometers
visual_df['x_um'] = visual_df['pos_x'] / 1000.0
visual_df['y_um'] = visual_df['pos_y'] / 1000.0
visual_df['z_um'] = visual_df['pos_z'] / 1000.0

# -------------------------------------------------------------------
# 3. High-Contrast Primary & Unique Color Mapping
# -------------------------------------------------------------------
# Distinct RGB / Primary colors per group
COLOR_MAP = {
    'Optic': '#0055FF',              # Pure Vibrant Blue
    'Visual Projection': '#FF0000',  # Pure Bright Red
    'Central': '#00FF00',             # Pure Lime Green
    'Descending': '#FF00FF',          # Bright Magenta / Fuchsia
    'Sensory': '#00FFFF',             # Pure Electric Cyan
    'Motor': '#FFFF00',               # Pure Yellow
    'Unclassified': '#808080'         # Neutral Gray
}

# -------------------------------------------------------------------
# 4. Build Interactive 3D WebGL Scene
# -------------------------------------------------------------------
print("3. Generating WebGL 3D Interactive Scene...")

fig = go.Figure()

# Add each group with its custom color
for s_class, group in visual_df.groupby('super_class_clean'):
    # Match key partially or default to Gray
    color = '#808080'
    for key, c_val in COLOR_MAP.items():
        if key.lower() in s_class.lower():
            color = c_val
            break

    fig.add_trace(go.Scatter3d(
        x=group['x_um'],
        y=group['y_um'],
        z=group['z_um'],
        mode='markers',
        name=f"{s_class} ({len(group):,})",
        marker=dict(
            size=group['display_size'],
            color=color,
            opacity=0.85,
            sizemode='diameter'
        ),
        # On-click / Hover Tooltip Card
        text=group.apply(
            lambda r: (
                f"<b>Neuron ID:</b> {int(r['root_id']) if pd.notnull(r['root_id']) else 'N/A'}<br>"
                f"<b>Class:</b> {r['super_class_clean']}<br>"
                f"<b>Type:</b> {r['cell_type_clean']}<br>"
                f"<b>Top NT:</b> {str(r.get('top_nt', 'Unknown')).title()}<br>"
                f"<b>Total Synapses:</b> {int(r['total_degree']):,}<br>"
                f"<b>In:</b> {int(r['in_degree']):,} | <b>Out:</b> {int(r['out_degree']):,}"
            ), axis=1
        ),
        hoverinfo='text'
    ))

# -------------------------------------------------------------------
# 5. Layout Configuration
# -------------------------------------------------------------------
fig.update_layout(
    title=dict(
        text="<b>FlyWire 79k Visual-to-Motor Connectome</b><br><sup>Primary Color Stream Identification | Click legend items to toggle pathways</sup>",
        font=dict(size=18, color="#ffffff"),
        x=0.02, y=0.96
    ),
    paper_bgcolor="#000000",
    plot_bgcolor="#000000",
    scene=dict(
        xaxis=dict(title="X (µm)", backgroundcolor="#000000", gridcolor="#222222", showbackground=True, zerolinecolor="#444444"),
        yaxis=dict(title="Y (µm)", backgroundcolor="#000000", gridcolor="#222222", showbackground=True, zerolinecolor="#444444"),
        zaxis=dict(title="Z (µm)", backgroundcolor="#000000", gridcolor="#222222", showbackground=True, zerolinecolor="#444444"),
        camera=dict(
            eye=dict(x=0.0, y=-1.8, z=0.8)
        )
    ),
    legend=dict(
        title=dict(text="<b>Neuron Super Class</b>", font=dict(color="#ffffff", size=12)),
        font=dict(color="#ffffff", size=11),
        bgcolor="rgba(20, 20, 20, 0.9)",
        bordercolor="#444444",
        borderwidth=1,
        x=0.01, y=0.85
    ),
    margin=dict(l=0, r=0, b=0, t=60)
)

# -------------------------------------------------------------------
# 6. Export to Standalone HTML
# -------------------------------------------------------------------
html_filename = "fly_visual_circuit_79k.html"
print(f"4. Saving interactive html file to '{html_filename}'...")
fig.write_html(
    html_filename,
    include_plotlyjs='cdn',
    full_html=True
)

print(f"Done! Open '{html_filename}' in your web browser.")
