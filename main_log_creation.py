import pandas as pd
import pm4py
import random
from evaluation.log_creation.formular_process import create_log as create_formular_process_log
from evaluation.log_creation.order_to_cash_process import create_log as create_order_to_cash_log
from pipelines.evaluation.steps.conformance_evaluation import ConformanceEvaluation
from pipelines.evaluation.steps.event_log_evaluation import EventLogCharacteristicEvaluation
from pipelines.evaluation.steps.syntactical_evaluation import SyntacticalEvaluation


def perform_sanity_check(complete_log: pd.DataFrame, scarce_log: pd.DataFrame, long_term_log: pd.DataFrame,
                         process_model_path: str):
    syntax_check = SyntacticalEvaluation(complete_log, scarce_log, [long_term_log], ['2'])
    syntax_check.run()
    syntax_check.print_to_console()

    conformance_check = ConformanceEvaluation(complete_log, scarce_log, [long_term_log], ['2'],
                                              process_model=pm4py.read_bpmn(
                                                  process_model_path)
                                              )
    conformance_check.run()
    conformance_check.print_to_console()

    statistic_check = EventLogCharacteristicEvaluation(complete_log, scarce_log, [long_term_log], ['2'])
    statistic_check.run()
    statistic_check.print_to_console()


def create_formular_process_data():
    start_date = "2023-01-01"
    end_date_scarcity = "2023-05-30"
    end_date = "2024-03-31"

    synthetic_log, scarce_log, long_term_log = create_formular_process_log.create_log(number_of_traces=1000,
                                                                                      number_to_create=50000,
                                                                                      percentage_scarce=0.05,
                                                                                      start_date=start_date,
                                                                                      end_date_scarcity=end_date_scarcity,
                                                                                      end_date=end_date,
                                                                                      max_loop_iterations_scarcity=2,
                                                                                      max_loop_iterations_long_term=4)
    perform_sanity_check(synthetic_log, scarce_log, long_term_log, 'data/models/formular_adapted_full_en.bpmn')
    pm4py.write_xes(synthetic_log, f'data/logs/artificial/Form_Process/form_processNew2.xes')


def create_order_to_cash_process_data():
    start_date = "2023-01-01"
    end_date_scarcity = "2023-05-30"
    end_date = "2024-03-31"

    # max_loop_iterations_long_term indicates how many reminders should be sent at most
    synthetic_log, scarce_log, long_term_log = create_order_to_cash_log.create_log(number_of_traces=1000,
                                                                                   number_to_create=50000,
                                                                                   percentage_scarce=0.05,
                                                                                   start_date=start_date,
                                                                                   end_date_scarcity=end_date_scarcity,
                                                                                   end_date=end_date,
                                                                                   max_loop_iterations_long_term=4)

    perform_sanity_check(synthetic_log, scarce_log, long_term_log, 'data/models/order_to_cash_full_en.bpmn')
    pm4py.write_xes(synthetic_log, f'data/logs/artificial/Order_to_Cash_Process/order_to_cash_process.xes')


def set_seeds():
    random.seed(567)


if __name__ == '__main__':
    set_seeds()
    create_formular_process_data()
    #create_order_to_cash_process_data()
