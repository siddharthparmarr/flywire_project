import numpy as np
import pandas as pd
from netpyne import sim, specs

# ==============================================================================
# 1. READ CSV METADATA AND CONNECTOME DATA
# ==============================================================================
print('1. Loading network connectome and neuron metadata...')
visual_df = pd.read_csv('visual_neurons_filtered.csv', low_memory=False)
connectome = pd.read_csv(
    '../data/raw/annotated_connectome.csv', low_memory=False
)

N = len(visual_df)
print(f'Total neurons loaded: {N:,}')

# Categorize visual hierarchy layers
visual_df['super_clean'] = (
    visual_df['super_class'].fillna('unclassified').str.lower()
)


def assign_layer(row):
  sc = row['super_clean']
  ct = str(row['cell_type']).upper()
  if 'sensory' in sc or ct.startswith('R'):
    return 0, 'Sensory_R1_R8'
  if 'optic' in sc or ct.startswith(('L1', 'L2', 'MI', 'TM')):
    return 1, 'Optic_Lobe'
  if 'central' in sc:
    return 2, 'Central_Brain'
  if 'projection' in sc or ct.startswith(('LC', 'LPLC')):
    return 3, 'Projection_VPNs'
  if 'descending' in sc or ct.startswith('DN'):
    return 4, 'Descending_Motor'
  return 2, 'Central_Brain'


layer_info = visual_df.apply(assign_layer, axis=1)
visual_df['layer_rank'] = [x[0] for x in layer_info]
visual_df['pop_label'] = [x[1] for x in layer_info]

# Sort neurons sequentially for layer indexing
visual_df = visual_df.sort_values(by=['layer_rank', 'cell_type']).reset_index(
    drop=True
)
visual_df['sorted_idx'] = visual_df.index
root_to_sorted = {r_id: idx for idx, r_id in enumerate(visual_df['root_id'])}

# Filter connectome
connectome_filtered = connectome[
    (connectome['pre_pt_root_id'].isin(root_to_sorted))
    & (connectome['post_pt_root_id'].isin(root_to_sorted))
].copy()

pre_indices = connectome_filtered['pre_pt_root_id'].map(root_to_sorted).values
post_indices = connectome_filtered['post_pt_root_id'].map(root_to_sorted).values
weights = connectome_filtered['weight'].values.astype(np.float32)

# ==============================================================================
# 2. NETPYNE SPECIFICATIONS (netParams)
# ==============================================================================
print('2. Building NetPyNE network parameters...')
netParams = specs.NetParams()

# Global 3D Dimensions
netParams.sizeX = 1000
netParams.sizeY = 1000
netParams.sizeZ = 1000

# A. Define Hodgkin-Huxley (HH) Single Compartment Cell Type
cell_rule = {
    'conds': {'cellType': 'HH_Neuron'},
    'secs': {
        'soma': {
            'geom': {'diam': 18.8, 'L': 18.8, 'Ra': 123.0},
            'mechs': {
                'hh': {
                    'gnabar': 0.12,  # Sodium conductance (S/cm^2)
                    'gkbar': 0.036,  # Potassium conductance (S/cm^2)
                    'gl': 0.0003,  # Leak conductance (S/cm^2)
                    'el': -54.3,  # Leak reversal potential (mV)
                }
            },
            'vinit': -65.0,  # Resting potential (mV)
            'threshold': -20.0,  # Spike detection threshold (mV)
        }
    },
}
netParams.cellParams['HH_Neuron_rule'] = cell_rule

# B. Create NetPyNE Populations by Layer Group
pop_names = visual_df['pop_label'].unique()
for pop_name in pop_names:
  pop_mask = visual_df['pop_label'] == pop_name
  num_cells = int(pop_mask.sum())
  netParams.popParams[pop_name] = {
      'cellType': 'HH_Neuron',
      'numCells': num_cells,
  }

# C. Define Synaptic Mechanism
netParams.synMechParams['exc_syn'] = {
    'mod': 'Exp2Syn',
    'tau1': 0.5,
    'tau2': 2.0,
    'e': 0.0,  # Reversal potential for excitatory synapse (mV)
}

# D. Map explicit pre-to-post connectome connections
# We scale the raw connectome weights to appropriate NetPyNE/NEURON conductance (uS)
weight_scale = 0.0001

for pre_idx, post_idx, w in zip(pre_indices, post_indices, weights):
  pre_pop = visual_df.loc[pre_idx, 'pop_label']
  post_pop = visual_df.loc[post_idx, 'pop_label']

  # Local index within population
  pre_pop_idx = int(
      pre_idx - visual_df[visual_df['pop_label'] == pre_pop].index[0]
  )
  post_pop_idx = int(
      post_idx - visual_df[visual_df['pop_label'] == post_pop].index[0]
  )

  conn_rule_label = f'{pre_pop}_{pre_pop_idx}_to_{post_pop}_{post_pop_idx}'
  netParams.connParams[conn_rule_label] = {
      'preConds': {'pop': pre_pop, 'cellList': [pre_pop_idx]},
      'postConds': {'pop': post_pop, 'cellList': [post_pop_idx]},
      'weight': float(w * weight_scale),
      'delay': 1.0,  # Synaptic delay in ms
      'synMech': 'exc_syn',
  }

# E. Stimulation: Apply Looming Input to Sensory Population
netParams.stimSourceParams['looming_input'] = {
    'type': 'NetStim',
    'rate': 100,  # 100 Hz driving spike input
    'noise': 0.1,
    'start': 0.0,
}

netParams.stimTargetParams['looming->Sensory'] = {
    'source': 'looming_input',
    'conds': {'pop': 'Sensory_R1_R8'},
    'weight': 0.01,
    'delay': 1.0,
    'synMech': 'exc_syn',
}

# ==============================================================================
# 3. SIMULATION CONFIGURATION (simConfig)
# ==============================================================================
print('3. Setting up NetPyNE simConfig options...')
simConfig = specs.SimConfig()

simConfig.duration = 50.0  # Total simulation time in ms
simConfig.dt = 0.01  # Integration time step
simConfig.hParams = {'celsius': 6.3, 'v_init': -65.0}

# Recording Configuration
simConfig.recordTraces = {
    'V_soma': {'sec': 'soma', 'loc': 0.5, 'var': 'v'}
}
simConfig.recordStep = 0.1
simConfig.recordCells = ['Descending_Motor']  # Track motor pathway traces

# Saving & Output
simConfig.filename = 'netpyne_visual_motor_sim'
simConfig.saveFileStep = 1000
simConfig.saveJson = False
simConfig.savePickle = False

# Plotting & Analysis Wrappers
simConfig.analysis['plotRaster'] = {
    'include': list(pop_names),
    'saveFig': 'netpyne_raster_plot.png',
    'showFig': False,
    'popRates': True,
    'orderInverse': True,
}

simConfig.analysis['plotTraces'] = {
    'include': [('Descending_Motor', [0, 1, 2])],
    'saveFig': 'netpyne_motor_traces.png',
    'showFig': False,
}

# ==============================================================================
# 4. INSTANTIATE, RUN SIMULATION & GENERATE PLOTS
# ==============================================================================
print('4. Instantiating network and running NEURON simulation...')
sim.createSimulateAnalyze(netParams=netParams, simConfig=simConfig)

print('Simulation finished! Raster and voltage traces saved successfully.')
