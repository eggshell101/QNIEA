import pandas as pd

def export_research_data(oh_list, v_list):
    all_data = []
    print("Starting Research Sweep...")
    
    for oh in oh_list:
        for v in v_list:
            solver = fluid_sim_v1(N=400, mode='real-world')
            history = solver.simulate(v_sep=v, Oh=oh, Bo=1.0)
            
            # Record final state metrics
            all_data.append({
                'Ohnesorge': oh,
                'Separation_Velocity': v,
                'Breakup_Time': history['t'][-1],
                'Final_Min_Radius': history['Rmin'][-1],
                'Final_Capillary_Energy': history['E_cap'][-1],
                'Status': 'Breakup' if history['Rmin'][-1] < 0.02 else 'Stable'
            })
            
    df = pd.DataFrame(all_data)
    df.to_csv('bridge_stability_data.csv', index=False)
    print("Data exported to 'bridge_stability_data.csv'. Ready for tables.")

# Run for a range of physical regimes
export_research_data(oh_list=[0.01, 0.1, 1.0], v_list=[0.0, 0.2, 0.5, 1.0])