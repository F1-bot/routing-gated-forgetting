#!/usr/bin/env bash
# Run ON THE DROPLET HOST (not in a container), once, right after the first login.
#   bash host_container.sh [HOSTDIR]
# 1. checks that the GPU is bound (/dev/kfd); on some freshly created droplets amdgpu fails to bind until one reboot;
# 2. chooses a persistent work directory: HOSTDIR if given, else <largest mounted filesystem>/rgf. It never formats or
#    mounts a disk: an unformatted scratch disk is only reported, with the commands to prepare it by hand;
# 3. starts a container "rgf" from the image of the provider's PyTorch container ("rocm"), with the GPU devices and the
#    work directory bind-mounted at /rgf, so data and checkpoints survive container restarts and scp/sftp can reach
#    them on the host side. The host path is written to /root/rgf_hostdir.txt (read by upload.ps1 and sync_back.ps1).
set -euo pipefail
HOSTDIR="${1:-}"
echo "== host: $(uname -srm); $(. /etc/os-release && echo "$PRETTY_NAME"); $(nproc) vCPU; $(free -g | awk '/Mem:/{print $2" GiB RAM"}')"
if [ ! -e /dev/kfd ]; then
  echo "ERROR: /dev/kfd is missing, the GPU is not bound. Reboot the droplet once ('sudo reboot'), log in again, re-run."
  exit 2
fi
ls -l /dev/kfd /dev/dri | head -5
command -v docker >/dev/null || { echo "ERROR: docker not found on the host"; exit 2; }
echo "== block devices"; lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT
# report large disks that carry no mounted filesystem (do not touch them)
lsblk -bdno NAME,SIZE,TYPE | awk '$3=="disk" && $2>3e12 {print $1}' | while read -r d; do
  if ! lsblk -no MOUNTPOINT "/dev/$d" | grep -q .; then
    echo "NOTE: /dev/$d (> 3 TB) has no mounted filesystem. To use it (this ERASES it), by hand:"
    echo "      mkfs.ext4 -L scratch /dev/$d && mkdir -p /mnt/scratch && mount /dev/$d /mnt/scratch"
    echo "      then re-run: bash host_container.sh /mnt/scratch/rgf"
  fi
done
if [ -z "$HOSTDIR" ]; then
  MP=$(df -B1 --output=avail,target -x tmpfs -x devtmpfs -x overlay -x squashfs 2>/dev/null | tail -n +2 | sort -n | tail -1 | awk '{print $2}')
  HOSTDIR="${MP%/}/rgf"
fi
mkdir -p "$HOSTDIR"/{incoming,ckpt,data/dclm,data/longctx,data/raw,code,results,state,outputs}
echo "$HOSTDIR" > /root/rgf_hostdir.txt
echo "== work directory $HOSTDIR"; df -h "$HOSTDIR"
IMG=$(docker inspect -f '{{.Config.Image}}' rocm 2>/dev/null || true)
[ -n "$IMG" ] || IMG=$(docker ps --format '{{.Image}}' | head -1)
[ -n "$IMG" ] || { echo "ERROR: no provider container found (docker ps is empty); give the image name as RGF_IMAGE"; exit 2; }
IMG="${RGF_IMAGE:-$IMG}"
echo "== image $IMG"
GVIDEO=$(getent group video | cut -d: -f3 || true)
GRENDER=$(getent group render | cut -d: -f3 || true)
GROUPS_ARGS=()
[ -n "$GVIDEO" ] && GROUPS_ARGS+=(--group-add "$GVIDEO")
[ -n "$GRENDER" ] && GROUPS_ARGS+=(--group-add "$GRENDER")
if docker ps -a --format '{{.Names}}' | grep -qx rgf; then
  docker start rgf >/dev/null
  echo "== container rgf already existed; started"
else
  docker run -d --name rgf --restart unless-stopped --network host --ipc host --shm-size 64g \
    --device /dev/kfd --device /dev/dri "${GROUPS_ARGS[@]}" \
    --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
    -v "$HOSTDIR":/rgf -w /rgf --entrypoint sleep "$IMG" infinity >/dev/null
  echo "== container rgf started"
fi
docker exec rgf bash -lc 'for p in python3 python /opt/conda/bin/python; do command -v $p >/dev/null && $p -c "import torch,sys; print(sys.executable, torch.__version__, torch.version.hip, torch.cuda.is_available())" 2>/dev/null && break; done' || true
cat <<EOF
== next steps
  upload from Windows:  powershell -File upload.ps1 -HostAlias rgf-mi300x       (targets $HOSTDIR)
  enter the container:  docker exec -it rgf bash
  inside, after the code bundle has arrived:
      mkdir -p /rgf/code && tar -xf /rgf/incoming/rgf_mi300x_code.tar -C /rgf/code
      bash /rgf/code/rgf_code/scripts/setup.sh --t0 "<droplet creation time, UTC, e.g. 2026-11-22T08:00:00Z>"
  long jobs: start them inside tmux on the host:  tmux new -s rgf  then  docker exec -it rgf bash
EOF
