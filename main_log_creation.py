import pm4py

from evaluation.log_creation.formular_process import create_log
from pipelines.evaluation.steps.conformance_evaluation import ConformanceEvaluation
from pipelines.evaluation.steps.event_log_evaluation import EventLogCharacteristicEvaluation
from pipelines.evaluation.steps.syntactical_evaluation import SyntacticalEvaluation


def create_formular_process_data():
    start_date = "2023-01-01"
    end_date_scarcity = "2023-05-30"
    end_date = "2024-03-31"

    synthetic_log, scarce_log, long_term_log = create_log.create_log(number_of_traces=1000,
                                                                     percentage_scarce=0.05,
                                                                     start_date=start_date,
                                                                     end_date_scarcity=end_date_scarcity,
                                                                     end_date=end_date,
                                                                     max_loop_iterations_scarcity=2,
                                                                     max_loop_iterations_long_term=4)

    pm4py.write_xes(synthetic_log, f'data/logs/artificial/Form_Process/form_process.xes')

    syn = SyntacticalEvaluation(synthetic_log, scarce_log, [long_term_log], ['2'])
    syn.run()
    syn.print_to_console()

    conf = ConformanceEvaluation(synthetic_log, scarce_log, [long_term_log], ['2'],
                                 process_model=pm4py.read_bpmn(
                                     f'data/models/formular_adapted_full_en.bpmn')
                                 )
    conf.run()
    conf.print_to_console()

    logc = EventLogCharacteristicEvaluation(synthetic_log, scarce_log, [long_term_log], ['2'])
    logc.run()
    logc.print_to_console()


def create_order_to_cash_process_data():
    pass


if __name__ == '__main__':
    create_formular_process_data()
    create_order_to_cash_process_data()
