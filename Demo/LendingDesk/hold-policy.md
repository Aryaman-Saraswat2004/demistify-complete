# Hold requests

Each unavailable item has one ordered waitlist. A new hold goes to the end. Sending the same request again preserves the reader's original place. The functions return new lists so the caller can retain the earlier state.

## Filling a request

When a copy returns, the first reader in the queue receives the offer. If the waitlist contains the labels A and B in that order, the offer goes to A and only B remains. An empty waitlist produces no offer.

## Cancelling a request

A cancellation removes that reader and preserves the order of the other requests. A nonempty waitlist blocks a renewal of the same item, so waiting readers have a chance to receive the next returned copy.
