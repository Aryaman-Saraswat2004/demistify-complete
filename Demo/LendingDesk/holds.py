"""Ordered hold requests for a copy that is currently on loan."""


def join_waitlist(waitlist, reader):
    """Append a reader once and preserve the arrival order of earlier hold requests."""
    if reader in waitlist:
        return list(waitlist)
    return [*waitlist, reader]


def cancel_request(waitlist, reader):
    """Remove a reader's hold without moving the remaining requests out of order."""
    return [request for request in waitlist if request != reader]


def offer_returned_copy(waitlist):
    """Offer the returned item to the first waiting reader and return the remaining queue."""
    if not waitlist:
        return None, []
    return waitlist[0], waitlist[1:]
