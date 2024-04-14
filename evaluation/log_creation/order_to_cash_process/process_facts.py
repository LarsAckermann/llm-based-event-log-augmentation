CHECK_ORDER = 'Check order'
CONFIRM_ORDER = 'Confirm order'
PERFORM_SERVICE = 'Perform service'
SEND_INVOICE = 'Send invoice'
CHECK_PAYMENT = 'Check payment'
ARCHIVE_ORDER = 'Archive order'
SEND_REMINDER = 'Send reminder'


# All duration are in second, tuple (min, max) represents the minimal duration (min) and the maximal duration (max)
# of the respective activity
DURATIONS = {
    CHECK_ORDER: (120, 600),
    CONFIRM_ORDER: (60, 120),
    PERFORM_SERVICE: (300, 7200),
    SEND_INVOICE: (360, 600),
    CHECK_PAYMENT: (172800, 604800),
    ARCHIVE_ORDER: (60, 120),
    SEND_REMINDER: (60, 120),
}