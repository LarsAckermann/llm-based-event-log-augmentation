import pm4py
import pandas as pd
pd.set_option('display.max_columns', None)


data_df = pm4py.read_xes(r'D:\Hospital_log\Hospital_Log.xes')

# the log is filtered on the top 5 variants
data_df = pm4py. filter_variants_top_k(data_df, 20)

# a directly - follows graph (DFG) is discovered from the log
dfg, start_activities, end_activities = pm4py.discover_dfg(data_df)

# a process tree is discovered using the inductive miner
process_tree = pm4py. discover_process_tree_inductive(data_df)
# the process tree is converted to an accepting Petri net
petri_net, initial_marking, final_marking = pm4py. convert_to_petri_net (process_tree)
process_tree = pm4py. discover_process_tree_inductive (data_df)
# the accepting Petri net is converted to a BPMN diagram
bpmn_diagram = pm4py.convert_to_bpmn(petri_net, initial_marking, final_marking )

# the discovered process models are shown on the screen as .svg images
pm4py.view_dfg(dfg, start_activities , end_activities , format ='svg')
pm4py.view_process_tree(process_tree , format='svg')
pm4py.view_petri_net(petri_net , initial_marking , final_marking , format ='svg')
pm4py.view_bpmn(bpmn_diagram , format ='svg')






