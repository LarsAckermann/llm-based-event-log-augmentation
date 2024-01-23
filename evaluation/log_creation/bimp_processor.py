
class BimpProcessor(postprocessing.AbstractProcessor):

    def __check_org_attribute(self, event) -> bool:
        try:
            resource = event['org:resource']
            if resource in self._role_mapping.values():
                if resource.split('-')[0] in self._activity_role_mapping[event['concept:name']]:
                    return True
            return False
        except KeyError:
            return False

    def add_missing_event_attributes(self, event_log: EventLog) -> EventLog:
        return event_log

    def remove_start_and_end_events(self, event_log: EventLog) -> EventLog:
        cleaned_event_log = EventLog()

        for trace in event_log:
            cleaned_trace = Trace(attributes=trace.attributes)

            for event in trace:
                if event['concept:name'] != 'EVENT 1 START' and event['concept:name'] != 'EVENT 14 END':
                    cleaned_trace.append(event)

            cleaned_event_log.append(cleaned_trace)

        return cleaned_event_log

    def filter_by_complete_events(self, event_log: EventLog) -> EventLog:
        cleaned_event_log = EventLog()

        for trace in event_log:
            cleaned_trace = Trace(attributes=trace.attributes)

            for event in trace:
                if event['lifecycle:transition'] == 'complete':
                    cleaned_trace.append(event)

            cleaned_event_log.append(cleaned_trace)

        return cleaned_event_log

    def remove_unnecessary_events(self, event_log: EventLog) -> EventLog:
        processed_event_log = event_log.__deepcopy__()
        processed_event_log = self.remove_start_and_end_events(processed_event_log)
        processed_event_log = self.filter_by_complete_events(processed_event_log)
        return processed_event_log

    def process_resources(self, event_log: EventLog) -> EventLog:
        processed_event_log = event_log.__deepcopy__()
        for trace in processed_event_log:
            for event in trace:
                if self.__check_org_attribute(event) is False:
                    # Select role
                    random.shuffle(self._activity_role_mapping[event['concept:name']])
                    selected_role = self._activity_role_mapping[event['concept:name']][0]

                    # Select executing unit
                    random.shuffle(self._role_mapping[selected_role])

                    event.__setitem__('org:resource', self._role_mapping[selected_role][0])

        return processed_event_log

    def process_timestamps(self, event_log: EventLog) -> EventLog:
        return self._specific_timestamp_processor(event_log, self._durations)

    def run(self, event_log: EventLog) -> EventLog:
        processed_event_log = event_log.__deepcopy__()
        processed_event_log = self.remove_unnecessary_events(processed_event_log)
        processed_event_log = self.add_missing_event_attributes(processed_event_log)
        processed_event_log = self.process_resources(processed_event_log)
        processed_event_log = self.process_timestamps(processed_event_log)
        return processed_event_log

