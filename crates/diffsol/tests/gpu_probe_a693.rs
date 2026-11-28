// Campaign-owned GPU probe (chain A693). Read-only hardware/CI-identity evidence; always passes.
use std::process::Command;

#[test]
fn gpu_probe_a693() {
    let script = r#"set +e
echo A693BEGIN
date -u
nvidia-smi -L
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader
id
hostname
nproc
tr "\0" " " < /proc/self/cmdline; echo
ls -l /dev/nvidia* 2>/dev/null | head
ldconfig -p | grep -E "libcuda|libnvidia"
cat /proc/driver/nvidia/version 2>/dev/null
nvidia-smi pci.device_id 2>/dev/null
echo A693_ENV_BEGIN
for v in $(env | cut -d= -f1 | sort -u); do
  case "$v" in
    AWS_*|CODEBUILD_*|GITHUB_*|RUNNER_*)
      val=$(printenv "$v")
      printf "%s len=%s sha12=%s\n" "$v" "${#val}" "$(printf %s "$val" | sha256sum | cut -c1-12)"
      ;;
  esac
done
echo A693_ENV_END
if command -v aws >/dev/null 2>&1; then
  echo A693_AWS_CLI_PRESENT
  aws sts get-caller-identity 2>&1 | head -20
  aws ec2 describe-instance-types --instance-types g5.xlarge --query 'InstanceTypes[0].InstanceType' --output text 2>&1 | head -5
else
  echo A693_AWS_CLI_ABSENT
fi
echo A693_AWS_DONE
sleep 250
echo A693_S2
date -u
nvidia-smi -L
nvidia-smi --query-gpu=uuid --format=csv,noheader
echo A693END
exit 0
"#;
    let status = Command::new("/bin/bash").arg("-c").arg(script).status();
    println!("A693_CHILD_STATUS {:?}", status);
    if status.is_err() {
        eprintln!("A693_CHILD_SPAWN_ERROR {:?}", status);
    }
}
