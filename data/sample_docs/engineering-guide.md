# Engineering Guide

## Code Review

Every change needs one approving review. Changes to motion control or safety code need two, and one of them must come from the Safety team. Reviewers respond within one working day.

## Branches and Releases

We use short-lived branches that merge into `main` at least every two days. Releases go out on Tuesdays and Thursdays at 11:00 CET. There are no releases on Fridays or in the last week of December.

## Feature Flags

New behaviour ships behind a flag that is off by default. Roll out to 5 percent of the fleet, wait 24 hours, then continue to 50 percent and 100 percent. Delete the flag within 30 days of full rollout.

## Testing

Unit tests must finish in under 10 minutes. Motion changes must also pass the simulator suite, `sim-suite-full`, which runs every night and takes about 3 hours.

## Database Changes

Migrations must be backward compatible with the previous release. Drop a column only after two releases have passed without any code reading it.

## On-call

Engineers are on call for one week at a time, about once every eight weeks. On-call weeks are paid with an allowance of 400 EUR, and each night-time page earns half a day of extra rest.
