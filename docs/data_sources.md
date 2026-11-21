# Data

## The networks

All networks come from the Transportation Networks for Research collection at
<https://github.com/bstabler/TransportationNetworks>, in TNTP format. They are not redistributed here.

`reproduction/tools/fetch_networks.py` clones the collection and checks out commit `d1639b4e`
(19 June 2025), the version the results were produced against, pinned as `PINNED_COMMIT` in
`endogenous_sue.config`. The script verifies the checkout. Set `ENDOGENOUS_SUE_DATA` to read from a clone
elsewhere.

The study reads the eighteen networks of `endogenous_sue.config.NETWORKS`. Three networks of the
collection are not read: Barcelona and Winnipeg give every link unit capacity, with capacity folded into
the BPR coefficient (`preflight.inspect_network` reports this as the unit-capacity criterion), and
Munich's network and trips files declare different zone counts.

The benchmark networks of the paper are the eight of `config.CERTIFICATE_TIER`. The free-flow screen
covers all eighteen, and the scale exhibit runs on Berlin-Center.

## How a network file is read

*Node numbering.* Everything downstream indexes per-node arrays by `id - 1`. Where a file numbers its
nodes otherwise, `tntp.parse_net` renumbers them, preserving order so that centroids stay first, and
returns the mapping. `parse_trips` is given that same mapping.

*Centroids.* A zero-cost connector leaves the cost to a destination unchanged, so the strict-decrease
rule never admits it. Three separate questions follow (may flow leave a zone, may it arrive at its
destination, may it transit a foreign centroid), and they are answered by three separate conditions in
`subnetwork.active_for_dest`.

*Chicago-Sketch.* Its header permits transit through zones, and each of its zones is joined to one road
node by one zero-cost connector in each direction. It is read with its zones as dedicated centroids
(`config.DEDICATED_CENTROID_NETWORKS`), as the other networks with centroid nodes declare, which changes no
support. `reproduction/tools/check_transit_reading.py` compares the two readings at every deposited flow.

*Berlin-Center.* Its 160 through links of zero free-flow cost are given the cost
`config.ZERO_COST_THROUGH_LINK_COST` in the scale exhibit.
