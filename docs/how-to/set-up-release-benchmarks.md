# Set up and run the release benchmark

How to prepare AWS and GitHub for the [release benchmark](../reference/benchmarks/release-benchmark.md),
and how to run it. Replace each `<PLACEHOLDER>`. Do not commit the real values.

## Prerequisites

- An AWS account with administrator rights, in `us-east-1`.
- Quota for 8 vCPUs of G instances (CUDA and Vulkan run at the same time) and 8 vCPUs of standard instances.
- Admin rights on the GitHub repository.

## 1. S3 bucket

1. Create a private bucket with public access blocked.
2. Upload the model files. Use these folders:

   | Folder | Files |
   |---|---|
   | `qwen4/` | The `Qwen4-35B-A3B-Q4_K_M` shards and `mtp-Qwen4-35B-A3B-Q8_0.gguf` |
   | `oss20/` | `gpt-oss-20b-MXFP4.gguf` and `eagle3-gpt-oss-20b-Q8_0.gguf` |
   | `q38/` | The `Qwen3.8-Flash-Next-Q4_K_M` shards and `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` |

3. Optional: add a lifecycle rule that deletes `results/` after 90 days.

## 2. Network

1. Choose a public subnet in `us-east-1` that offers both machine types.
2. Create a security group in its VPC with no inbound rules. Keep the outbound rule.

## 3. Role for the benchmark machine

Create a role for EC2 with an instance profile of the same name. Trust policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "ec2.amazonaws.com"},
    "Action": "sts:AssumeRole"
  }]
}
```

Permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "s3:GetObject",
      "Resource": [
        "arn:aws:s3:::<BUCKET>/qwen4/*",
        "arn:aws:s3:::<BUCKET>/oss20/*",
        "arn:aws:s3:::<BUCKET>/q38/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::<BUCKET>",
      "Condition": {"StringLike": {"s3:prefix": ["qwen4/*", "oss20/*", "q38/*"]}}
    },
    {
      "Effect": "Allow",
      "Action": "s3:PutObject",
      "Resource": "arn:aws:s3:::<BUCKET>/results/*"
    }
  ]
}
```

## 4. Role for GitHub Actions

1. Add the OIDC provider `token.actions.githubusercontent.com` with audience `sts.amazonaws.com`, if the account has none.
2. Get the subject prefix:

```bash
gh api repos/<OWNER>/<REPO>/actions/oidc/customization/sub --jq .sub_claim_prefix
```

The prefix can contain owner and repository ids, for example `repo:<OWNER>@<OWNER_ID>/<REPO>@<REPO_ID>`, and AWS refuses the login if the trust policy has a different value. Use it as `<SUBJECT_PREFIX>` in the next step.

3. Create a role with maximum session duration 6 hours. Trust policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "arn:aws:iam::<ACCOUNT>:oidc-provider/token.actions.githubusercontent.com"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {"StringEquals": {
      "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
      "token.actions.githubusercontent.com:sub": "<SUBJECT_PREFIX>:environment:release-benchmarks"
    }}
  }]
}
```

4. Attach these permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "ec2:RunInstances",
      "Resource": "arn:aws:ec2:us-east-1:<ACCOUNT>:instance/*",
      "Condition": {
        "StringEquals": {
          "ec2:InstanceType": ["c7gd.2xlarge", "g4dn.xlarge"],
          "ec2:MetadataHttpTokens": "required",
          "aws:RequestTag/bench": "release"
        },
        "ArnEquals": {"ec2:InstanceProfile": "arn:aws:iam::<ACCOUNT>:instance-profile/<INSTANCE_PROFILE>"}
      }
    },
    {
      "Effect": "Allow",
      "Action": "ec2:RunInstances",
      "Resource": [
        "arn:aws:ec2:us-east-1::image/*",
        "arn:aws:ec2:us-east-1::snapshot/*",
        "arn:aws:ec2:us-east-1:<ACCOUNT>:volume/*",
        "arn:aws:ec2:us-east-1:<ACCOUNT>:network-interface/*",
        "arn:aws:ec2:us-east-1:<ACCOUNT>:subnet/<SUBNET>",
        "arn:aws:ec2:us-east-1:<ACCOUNT>:security-group/<SECURITY_GROUP>"
      ]
    },
    {
      "Effect": "Allow",
      "Action": "ec2:CreateTags",
      "Resource": "arn:aws:ec2:us-east-1:<ACCOUNT>:*/*",
      "Condition": {"StringEquals": {"ec2:CreateAction": "RunInstances"}}
    },
    {
      "Effect": "Allow",
      "Action": "ec2:DescribeInstances",
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": "ec2:TerminateInstances",
      "Resource": "arn:aws:ec2:us-east-1:<ACCOUNT>:instance/*",
      "Condition": {"StringEquals": {"ec2:ResourceTag/bench": "release"}}
    },
    {
      "Effect": "Allow",
      "Action": "iam:PassRole",
      "Resource": "arn:aws:iam::<ACCOUNT>:role/<INSTANCE_ROLE>",
      "Condition": {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}}
    },
    {
      "Effect": "Allow",
      "Action": "ssm:GetParameters",
      "Resource": [
        "arn:aws:ssm:us-east-1::parameter/aws/service/canonical/ubuntu/server/24.04/*",
        "arn:aws:ssm:us-east-1::parameter/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::<BUCKET>/results/*"
    },
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::<BUCKET>",
      "Condition": {"StringLike": {"s3:prefix": "results/*"}}
    }
  ]
}
```

## 5. GitHub settings

1. Create the environment `release-benchmarks`. Limit its deployment branches and tags to the branch `main` and the tag pattern `v*`.
2. Add these environment secrets. GitHub masks secrets in logs.

   | Secret | Value |
   |---|---|
   | `AWS_BENCH_ROLE_ARN` | ARN of the GitHub Actions role |
   | `AWS_BENCH_BUCKET` | Bucket name |
   | `AWS_BENCH_INSTANCE_PROFILE` | Instance profile name |
   | `AWS_BENCH_SECURITY_GROUP` | Security group id |
   | `AWS_BENCH_SUBNET` | Subnet id |

3. For the result pull request, install the release GitHub App on this repository.
   Give it write access to contents and pull requests.
   The workflow uses the existing `RELEASE_APP_ID` variable and `RELEASE_APP_PRIVATE_KEY` secret.

Without the secrets, the workflow skips with a notice. Without the app, it opens no pull request,
and the two result pages are in the job summary and the artifacts.

## Run it on GitHub

The workflow file must be on `main`.

Without a version, each machine builds the newest commit of `main`. It needs no tag and no release:

```bash
gh workflow run release-benchmark.yml
gh run watch
```

To use the files of a release or a candidate, name it:

```bash
gh workflow run release-benchmark.yml -f version=0.2.0-rc.1
```

A run on `main` or on a candidate opens no pull request. The two result pages are in the job summary.
After a run, check that EC2 shows no running `release-bench-*` machine.

## Run it by hand

On a Linux or macOS machine that has the engines and models. The script needs one folder for each model.
On a Mac, use `--backend metal` with the macOS archives of the releases. Run on AC power, with other programs closed. No root access is needed.

```bash
just bench-release run --backend cpu --version 0.2.0 --previous-version 0.1.4 \
  --new <NEW_THETASPOOL> --previous <PREVIOUS_THETASPOOL> \
  --llama <LLAMA_DIR>/llama-completion --llama-version <TAG> \
  --models <MODELS_DIR> --out target/release-bench
just bench-release render target/release-bench/page.md target/release-bench/results-cpu.json
```

`render` writes `page.md`, with all metrics, and `page-summary.md`, with the comparisons.

On Linux without root access, short runs are marked `cache not emptied`.
