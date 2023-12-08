import typing
import pm4py
import itertools
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from pm4py.objects.log.obj import EventLog
from utils import event_log_utils


class DirectlyFollowGraphsEvaluator:
    @staticmethod
    def apply(complete_log: EventLog | pd.DataFrame, train_log: EventLog | pd.DataFrame, aug_event_log: EventLog | pd.DataFrame):
        activities = event_log_utils.get_activities(complete_log)
        dfg_event_log = DirectlyFollowGraphsEvaluator.create_dfg(train_log)
        dfg_augmented_log = DirectlyFollowGraphsEvaluator.create_dfg(aug_event_log)

        only_org, only_aug = DirectlyFollowGraphsEvaluator.get_differences_of_dfg(dfg_event_log, dfg_augmented_log)
        print(f'Only ORG: {only_org}')
        print(f'Only AUG: {only_aug}')

        DirectlyFollowGraphsEvaluator.heatmap_from_dfg(dfg_event_log, activities)
        DirectlyFollowGraphsEvaluator.heatmap_from_dfg(dfg_augmented_log, activities)


    @staticmethod
    def create_dfg(event_log, show=False) -> typing.Dict:
        performance_dfg, start_activities, end_activities = pm4py.discover_dfg(event_log)
        if show:
            pm4py.view_performance_dfg(performance_dfg, start_activities, end_activities)
        return performance_dfg

    @staticmethod
    def get_differences_of_dfg(dfg_1: typing.Dict, dfg_2: typing.Dict) -> typing.Tuple[typing.Set, typing.Set]:
        edges_dfg_1 = set(dfg_1.keys())
        edges_dfg_2 = set(dfg_2.keys())

        only_dfg_1 = edges_dfg_1.difference(edges_dfg_2)
        only_dfg_2 = edges_dfg_2.difference(edges_dfg_1)
        return only_dfg_1, only_dfg_2

    @staticmethod
    def heatmap_from_dfg(dfg: typing.Dict, reference_activities: typing.Set[str], vmin: int = 0, vmax: int = 5000):
        """
        :param vmin: min value in heatmap
        :param vmax: max value in heatmap
        :param dfg: A direct follows graph
        :param reference_activities: All activities that can occur in an event log
        :return:
        """

        pairs = itertools.product(reference_activities, reference_activities)

        lines = []
        for t in pairs:
            if t in dfg.keys():
                lines.append([t[0], t[1], dfg[t]])
            else:
                lines.append([t[0], t[1], 0])

        lines_df = pd.DataFrame(lines, columns=['From', 'To', 'Count'])
        lines_df = lines_df.pivot(index='From', columns='To', values='Count')

        print(lines_df)

        fig = plt.figure()
        sns.set_theme()
        sns.heatmap(data=lines_df, vmin=vmin, vmax=vmax, annot=True)
        plt.tight_layout()
        plt.show()
