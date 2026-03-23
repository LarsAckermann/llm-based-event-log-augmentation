import pm4py
from process_differences import draw_venn, overlay_dfg_differences, plot_prefix_suffix_validity

if __name__ == "__main__":

    output_base_path = "./img/"

    logs = [
        # 'Helpdesk', 
        # 'Sepsis', 
        'Order_to_Cash', 
        # 'Form_Process'
    ]
    for current_log in logs:
        scarce = pm4py.read_xes(f'./data/prepared/{current_log}/scarce.xes') # The reduced log, which is the basis for augmentation
        aug = pm4py.read_xes(f'./data/prepared/{current_log}/aug.xes') # The augmented log, which contains the new process variants
        full = pm4py.read_xes(f'./data/prepared/{current_log}/full.xes') # The full log, i.e., the original log, which contains all actually observed process variants.

    
        overlay_dfg_differences(full, scarce, aug, current_log)

        draw_venn(full, scarce, aug, current_log)
        
        plot_prefix_suffix_validity(full, scarce, aug, current_log, output_base_path) 