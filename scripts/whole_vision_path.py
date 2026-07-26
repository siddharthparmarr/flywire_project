import pandas as pd

# Load annotations dataset
df = pd.read_csv("../data/raw/flywire_annotations.csv")

# 1. Broad filter matching vision across hierarchical metadata
visual_mask = (
    # Direct class categories
    df['super_class'].astype(str).str.contains('visual', case=False, na=False) |
    df['cell_class'].astype(str).str.contains('visual|optic|photoreceptor', case=False, na=False) |
    
    # Specific visual cell type prefixes (LC = Lobula Columnar, LPLC = Lobula Plate-Lobula Columnar, 
    # LPC = Lobula Plate Columnar, R = Photoreceptors R1-R8, Mi/Tm/Dm/Pm = Optic Lobe Intrinsic)
    df['cell_type'].astype(str).str.contains('^LC|^LPLC|^LPC|^VS|^HS|^R[1-8]|^Mi|^Tm|^Dm|^Pm|^C[23]|^T[1-5]', case=False, na=False)
)

# Filter dataset
visual_neurons = df[visual_mask].copy()

print(f"Total visual-related neurons found: {len(visual_neurons):,}")

# 2. View summary counts by category
print("\n--- Breakdown by Super Class ---")
print(visual_neurons['super_class'].value_counts(dropna=False))

print("\n--- Breakdown by Cell Class ---")
print(visual_neurons['cell_class'].value_counts(dropna=False))

# 3. Export to CSV for downstream circuit analysis
visual_neurons.to_csv("visual_neurons_filtered.csv", index=False)
print("\nSaved visual-related subset to 'visual_neurons_filtered.csv'")
