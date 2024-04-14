SELECT_A_FORM = 'Select a form'
DOWNLOAD_THE_FORM = 'Download the form'
SEARCH_REQUIRED_INFORMATION_FOR_FORM = 'Search required information for form'
CHECK_THE_INFORMATION_FOUND_FOR_COMPLETENESS = 'Check the information found for completeness'
ENTER_MASTER_DATA_IN_THE_FORM = 'Enter master data in the form'
ENTER_MEASURES_IN_THE_FORM = 'Enter measures in the form'
CHECK_COMPLETENESS_OF_FORM = 'Check completeness of form (optional)'
PRINT_THE_FORM = 'Print the form'
SCAN_PRINTED_FORM = 'Scan printed form'
SEND_FORM_ANALOGOUSLY = 'Send form analogously'
SEND_FORM_DIGITALLY = 'Send form digitally'

# All duration are in second, tuple (min, max) represents the minimal duration (min) and the maximal duration (max)
# of the respective activity
DURATIONS = {
    SELECT_A_FORM: (5, 120),
    DOWNLOAD_THE_FORM: (2, 20),
    SEARCH_REQUIRED_INFORMATION_FOR_FORM: (360, 560),
    CHECK_THE_INFORMATION_FOUND_FOR_COMPLETENESS: (240, 1800),
    ENTER_MASTER_DATA_IN_THE_FORM: (120, 560),
    ENTER_MEASURES_IN_THE_FORM: (560, 1800),
    CHECK_COMPLETENESS_OF_FORM: (300, 600),
    PRINT_THE_FORM: (20, 60),
    SCAN_PRINTED_FORM: (60, 120),
    SEND_FORM_ANALOGOUSLY: (180, 520),
    SEND_FORM_DIGITALLY: (10, 60)
}