# Incident Response Runbook

## Severity Levels

| Level | Meaning | First response |
|---|---|---|
| SEV1 | Safety risk or full outage | 5 minutes |
| SEV2 | Major feature unavailable for several customers | 15 minutes |
| SEV3 | Degraded performance or a single customer affected | 4 hours |
| SEV4 | Cosmetic problem | Next working day |

## Declaring an Incident

Anyone can declare an incident. Run `/incident declare` in the operations channel. The on-call engineer becomes incident commander until they hand the role over explicitly.

If there is any risk of injury, press the emergency stop first and declare the incident second.

## Escalation

If the on-call engineer does not acknowledge a SEV1 page within 5 minutes, the secondary on-call is paged. After another 10 minutes the Head of Engineering is phoned.

## Customer Communication

For SEV1 and SEV2, publish the first status page update within 20 minutes of the declaration and update it every 30 minutes until the incident is resolved.

## Rollback

Roll back first and investigate later. Use `fleetctl rollback --to previous` to return the fleet service to the last healthy release. A rollback takes about 4 minutes. Database migrations are not reverted by this command.

## Post-incident Review

A written review is due within 5 working days for every SEV1 and SEV2. Reviews are blameless: they describe how the system allowed the failure, not who caused it.
