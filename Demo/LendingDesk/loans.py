"""Loan periods, renewals and overdue fees for a small lending desk."""

LOAN_DAYS = 14
MAX_RENEWALS = 2
GRACE_DAYS = 2
DAILY_FEE_CENTS = 25
MAX_FEE_CENTS = 300


def due_day(checkout_day):
    """A new loan is due fourteen days after checkout on the integer day clock."""
    if checkout_day < 0:
        raise ValueError("Checkout day must be zero or later")
    return checkout_day + LOAN_DAYS


def renew(current_due, today, renewals_used, waiting_readers):
    """Extend the existing due date when the loan is current and no reader has a hold."""
    if today > current_due:
        raise ValueError("Overdue loans cannot be renewed")
    if renewals_used >= MAX_RENEWALS:
        raise ValueError("Renewal allowance exhausted")
    if waiting_readers:
        raise ValueError("Another reader is waiting for the item")
    return current_due + LOAN_DAYS


def overdue_fee_cents(due, returned):
    """Charge only for late days beyond the grace period and cap the total in cents."""
    chargeable_days = max(0, returned - due - GRACE_DAYS)
    calculated_fee = chargeable_days * DAILY_FEE_CENTS
    return min(calculated_fee, MAX_FEE_CENTS)
