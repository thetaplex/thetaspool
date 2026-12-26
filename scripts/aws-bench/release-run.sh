#!/bin/bash
# Runs on the CI runner (or by hand with AWS credentials): one benchmark machine per backend.
#   release-run.sh run      start the machine, wait for its results in S3, fetch them into ./out
#   release-run.sh cleanup  delete the machine and check that it is gone
# Settings: BACKEND RUN_ID VERSION PREVIOUS LLAMA_RELEASE LLAMA_TAG REPO SHA
#   BUCKET INSTANCE_PROFILE SECURITY_GROUP SUBNET
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
# Minutes. The machine ends itself, and the wait stops later, below GitHub's 360.
LIFETIME=330
WAIT=340

machines() {
  aws ec2 describe-instances --query 'Reservations[].Instances[].InstanceId' --output text --filters \
    "Name=tag:bench-run,Values=$RUN_ID" "Name=tag:bench-backend,Values=$BACKEND" \
    "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped"
}

# Finds the machine by its tags, which run-instances sets with the launch. So a job that was
# cancelled during or just after the launch still deletes it.
cleanup() {
  ids=$(machines)
  if [ -z "$ids" ]; then
    sleep 30 # a machine started seconds ago may not be listed yet
    ids=$(machines)
  fi
  if [ -z "$ids" ]; then
    echo "no machine to delete"
    return
  fi
  # shellcheck disable=SC2086
  aws ec2 terminate-instances --instance-ids $ids >/dev/null
  # shellcheck disable=SC2086
  if ! aws ec2 wait instance-terminated --instance-ids $ids; then
    echo "::error::could not confirm that $ids is terminated; check EC2 now" >&2
    return 1
  fi
  echo "terminated: $ids"
}

run() {
  case "$BACKEND" in
    cpu)
      type=c7gd.2xlarge
      ami=/aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id ;;
    cuda | vulkan)
      type=g4dn.2xlarge
      ami=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id ;;
    *) echo "unknown backend: $BACKEND" >&2; exit 1 ;;
  esac
  dir=$(mktemp -d)
  {
    echo '#!/bin/bash'
    echo "shutdown -h +$LIFETIME"
    for v in BACKEND RUN_ID VERSION PREVIOUS LLAMA_RELEASE LLAMA_TAG REPO SHA BUCKET; do
      printf '%s=%q\n' "$v" "${!v}"
    done
    tail -n +2 "$(dirname "$0")/release.sh"
  } > "$dir/user-data"
  tags="{Key=Name,Value=release-bench-$BACKEND},{Key=bench,Value=release},{Key=bench-run,Value=$RUN_ID},{Key=bench-backend,Value=$BACKEND}"
  id=$(aws ec2 run-instances --instance-type "$type" --image-id "resolve:ssm:$ami" \
    --iam-instance-profile "Name=$INSTANCE_PROFILE" \
    --network-interfaces "DeviceIndex=0,SubnetId=$SUBNET,Groups=$SECURITY_GROUP,AssociatePublicIpAddress=true" \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=1 \
    --instance-initiated-shutdown-behavior terminate \
    --user-data "file://$dir/user-data" \
    --tag-specifications "ResourceType=instance,Tags=[$tags]" "ResourceType=volume,Tags=[$tags]" \
    --query 'Instances[0].InstanceId' --output text)
  echo "started $type $id"

  dest="s3://$BUCKET/results/$RUN_ID/$BACKEND"
  status=""
  for _ in $(seq "$WAIT"); do
    sleep 60
    status=$(aws s3 cp "$dest/status" - 2>/dev/null) && break
    state=$(aws ec2 describe-instances --instance-ids "$id" \
      --query 'Reservations[0].Instances[0].State.Name' --output text) || continue
    if [ "$state" = terminated ] || [ "$state" = shutting-down ]; then
      status=$(aws s3 cp "$dest/status" - 2>/dev/null) || true
      break
    fi
  done
  mkdir -p out
  aws s3 cp --only-show-errors --recursive "$dest/" out/ || true
  # The log and the artifacts of a public repository are public.
  if [ -f out/log.txt ]; then
    sed -E "s/$BUCKET/<bucket>/g; s/(^|[^0-9.])[0-9]{12}([^0-9.]|$)/\1<account>\2/g" out/log.txt > "$dir/log.txt"
    mv "$dir/log.txt" out/log.txt
    tail -n 40 out/log.txt
  fi
  if [ "$status" != 0 ]; then
    echo "::error::$BACKEND benchmark did not finish (status: ${status:-none})" >&2
    exit 1
  fi
}

case "${1:-}" in
  run) run ;;
  cleanup) cleanup ;;
  *) echo "usage: release-run.sh run|cleanup" >&2; exit 2 ;;
esac
