# Airline Dataset Data Dictionary

| Variable | Type | Description |
|---|---|---|
| satisfaction | categorical/target | Passenger satisfaction label: `satisfied` or `neutral or dissatisfied` |
| Gender | categorical | Passenger gender |
| Customer Type | categorical | Loyal or disloyal customer |
| Age | numeric | Passenger age |
| Type of Travel | categorical | Personal or business travel |
| Class | categorical | Economy, Economy Plus or Business cabin |
| Flight Distance | numeric | Flight distance |
| Departure Delay in Minutes | numeric | Minutes departing after the scheduled time |
| Arrival Delay in Minutes | numeric | Minutes arriving after the scheduled time |
| Departure/Arrival time convenient | ordinal rating | Passenger rating from 0 to 5 |
| Ease of Online booking | ordinal rating | Passenger rating from 0 to 5 |
| Gate location | ordinal rating | Passenger rating from 0 to 5 |
| Food and drink | ordinal rating | Passenger rating from 0 to 5 |
| Online boarding | ordinal rating | Passenger rating from 0 to 5 |
| Seat comfort | ordinal rating | Passenger rating from 0 to 5 |
| Inflight entertainment | ordinal rating | Passenger rating from 0 to 5 |
| On-board service | ordinal rating | Passenger rating from 0 to 5 |
| Leg room service | ordinal rating | Passenger rating from 0 to 5 |
| Baggage handling | ordinal rating | Passenger rating from 0 to 5 |
| Checkin service | ordinal rating | Passenger rating from 0 to 5 |
| Inflight service | ordinal rating | Passenger rating from 0 to 5 |
| Cleanliness | ordinal rating | Passenger rating from 0 to 5 |
| Inflight wifi service | ordinal rating | Passenger rating from 0 to 5 |
| Total delay | engineered numeric | Departure delay plus arrival delay |
| Mean service rating | engineered numeric | Mean of available service ratings |

Identifiers such as `id` and `Unnamed: 0` are removed because they have no predictive meaning. Rating value `0` is treated as its own level in the main study because it represents not applicable; an alternative preprocessing experiment treats it as missing.
