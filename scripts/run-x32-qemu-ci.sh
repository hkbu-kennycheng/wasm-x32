#!/usr/bin/env bash
# =============================================================================
# Cork — Run a Gentoo x32 (ILP32) build/test script inside a QEMU system VM
#
# Most Linux distributions (including GitHub-hosted ubuntu-latest runners)
# ship kernels with CONFIG_X86_X32_DISABLED=y or without CONFIG_X86_X32_ABI,
# so x32 containers cannot execute directly on the host kernel. This script:
#   1. Locates (or downloads) an x32-capable x86_64 Linux kernel (verifying
#      CONFIG_X86_X32_ABI=y, falling back to Debian's amd64 kernel if needed).
#   2. Exports the Gentoo x32 Docker image into a sparse ext4 rootfs image,
#      pruning Docker layers immediately to minimize peak disk usage.
#   3. Builds a minimal busybox initramfs with virtio + ext4 + 9p drivers.
#   4. Boots qemu-system-x86_64 with `syscall.x32=y` (using KVM if available,
#      otherwise TCG), mounts the Cork repo via 9p at /cork, runs the guest
#      command script, and propagates its exact exit code back to the host.
#
# Usage:
#   scripts/run-x32-qemu-ci.sh <guest-script-path>
#
# Environment variables:
#   CORK_X32_IMAGE   Docker image (default: docker.io/kennycheng/gentoo-stage4:x32-systemd)
#   CORK_X32_VM_DIR  Working dir for VM images (default: /tmp/cork-x32-vm)
#   CORK_X32_MEM     VM RAM (default: 4096M)
#   CORK_X32_CPUS    VM vCPUs (default: nproc, capped at 4)
# =============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <guest-script-path>" >&2
  exit 2
fi

GUEST_SCRIPT="$1"
[[ -f "${GUEST_SCRIPT}" ]] || { echo "ERROR: guest script not found: ${GUEST_SCRIPT}" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${CORK_X32_IMAGE:-docker.io/kennycheng/gentoo-stage4:x32-systemd}"
VM_DIR="${CORK_X32_VM_DIR:-/tmp/cork-x32-vm}"
if [[ -n "${CORK_X32_MEM:-}" ]]; then
  VM_MEM="${CORK_X32_MEM}"
else
  HOST_MEM_MB="$(awk '/MemTotal:/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 8192)"
  # Give the VM up to 8192M on 16GB+ hosts while leaving ~4GB for host/QEMU overhead.
  GUEST_MB=$(( HOST_MEM_MB - 4096 ))
  (( GUEST_MB > 8192 )) && GUEST_MB=8192
  (( GUEST_MB < 4096 )) && GUEST_MB=4096
  VM_MEM="${GUEST_MB}M"
fi
HOST_CPUS="$(nproc 2>/dev/null || echo 2)"
VM_CPUS="${CORK_X32_CPUS:-$(( HOST_CPUS > 4 ? 4 : HOST_CPUS ))}"

mkdir -p "${VM_DIR}"

# ---------------------------------------------------------------------------
# 1. Locate an x32-capable x86_64 kernel + modules directory
# ---------------------------------------------------------------------------
VMLINUZ=""
MOD_DIR=""

check_kernel_x32() {
  local cfg="$1"
  [[ -r "${cfg}" ]] && grep -q "^CONFIG_X86_X32_ABI=y" "${cfg}"
}

download_debian_x32_kernel() {
  echo "[x32-qemu] Fetching Debian bookworm amd64 kernel (CONFIG_X86_X32_ABI=y)..."
  rm -rf "${VM_DIR}/kernel"
  mkdir -p "${VM_DIR}/kernel"
  local mirror="https://deb.debian.org/debian"
  local pkg_path
  pkg_path="$(curl -fsSL "${mirror}/dists/bookworm/main/binary-amd64/Packages.xz" \
    | xz -dc \
    | awk '
      /^Package: linux-image-6\.1\.[0-9]+-[0-9]+-amd64$/ { found=1 }
      found && /^Filename: / { print $2; exit }
      /^$/ { found=0 }
    ')"
  if [[ -z "${pkg_path}" ]]; then
    pkg_path="$(curl -fsSL "${mirror}/dists/trixie/main/binary-amd64/Packages.xz" \
      | xz -dc \
      | awk '
        /^Package: linux-image-[0-9]+\.[0-9]+\.[0-9]+-[0-9]+-amd64$/ { found=1 }
        found && /^Filename: / { print $2; exit }
        /^$/ { found=0 }
      ')"
  fi
  [[ -n "${pkg_path}" ]] || { echo "ERROR: Failed to locate Debian amd64 kernel package" >&2; exit 1; }
  echo "[x32-qemu] Downloading ${mirror}/${pkg_path}..."
  curl -fsSL "${mirror}/${pkg_path}" -o "${VM_DIR}/kernel/kpkg.deb"
  dpkg-deb -x "${VM_DIR}/kernel/kpkg.deb" "${VM_DIR}/kernel"
  rm -f "${VM_DIR}/kernel/kpkg.deb"
}

HOST_REL="$(uname -r)"
if check_kernel_x32 "/boot/config-${HOST_REL}" && [[ -r "/boot/vmlinuz-${HOST_REL}" ]]; then
  VMLINUZ="/boot/vmlinuz-${HOST_REL}"
  MOD_DIR="/lib/modules/${HOST_REL}"
  echo "[x32-qemu] Using host kernel ${HOST_REL} (CONFIG_X86_X32_ABI=y)"
else
  for cfg in /boot/config-*; do
    [[ -r "${cfg}" ]] || continue
    rel="${cfg#/boot/config-}"
    if check_kernel_x32 "${cfg}" && [[ -r "/boot/vmlinuz-${rel}" ]]; then
      VMLINUZ="/boot/vmlinuz-${rel}"
      MOD_DIR="/lib/modules/${rel}"
      echo "[x32-qemu] Using installed kernel ${rel} (CONFIG_X86_X32_ABI=y)"
      break
    fi
  done
fi

if [[ -z "${VMLINUZ}" ]]; then
  if [[ ! -f "${VM_DIR}/vmlinuz" || ! -f "${VM_DIR}/initrd.img" ]]; then
    download_debian_x32_kernel
    VMLINUZ="$(find "${VM_DIR}/kernel/boot" -maxdepth 1 -name 'vmlinuz-*' | head -n 1)"
    KREL="${VMLINUZ##*/vmlinuz-}"
    KCFG="${VM_DIR}/kernel/boot/config-${KREL}"
    if ! check_kernel_x32 "${KCFG}"; then
      echo "ERROR: Extracted kernel ${KREL} does not have CONFIG_X86_X32_ABI=y" >&2
      exit 1
    fi
    MOD_DIR="${VM_DIR}/kernel/lib/modules/${KREL}"
    [[ -d "${MOD_DIR}" ]] || MOD_DIR="${VM_DIR}/kernel/usr/lib/modules/${KREL}"
    echo "[x32-qemu] Verified CONFIG_X86_X32_ABI=y in Debian kernel ${KREL}"
  else
    VMLINUZ="${VM_DIR}/vmlinuz"
  fi
fi

# Copy kernel to VM_DIR/vmlinuz so it is readable and independent of extracted dir
if [[ "${VMLINUZ}" != "${VM_DIR}/vmlinuz" ]]; then
  if [[ -r "${VMLINUZ}" ]]; then
    cp "${VMLINUZ}" "${VM_DIR}/vmlinuz"
  else
    sudo cp "${VMLINUZ}" "${VM_DIR}/vmlinuz"
    sudo chmod 644 "${VM_DIR}/vmlinuz"
  fi
  VMLINUZ="${VM_DIR}/vmlinuz"
fi

# ---------------------------------------------------------------------------
# 2. Build minimal busybox initramfs with virtio + ext4 + 9p modules
# ---------------------------------------------------------------------------
INITRD="${VM_DIR}/initrd.img"
if [[ ! -f "${INITRD}" ]]; then
  echo "[x32-qemu] Building busybox initramfs..."
  IR="${VM_DIR}/initramfs-root"
  rm -rf "${IR}"
  mkdir -p "${IR}"/{bin,sbin,etc,proc,sys,dev,mnt,lib/modules}
  cp "$(command -v busybox)" "${IR}/bin/busybox"
  chmod +x "${IR}/bin/busybox"
  for cmd in sh mount umount mkdir sleep switch_root insmod mknod echo cat ls sync poweroff; do
    ln -sf busybox "${IR}/bin/${cmd}"
  done

  # Extracted .deb kernels do not ship a pre-built modules.dep; generate it via depmod.
  if [[ ! -f "${MOD_DIR}/modules.dep" ]]; then
    KREL_NAME="$(basename "${MOD_DIR}")"
    BASE_DIR="$(dirname "$(dirname "$(dirname "${MOD_DIR}")")")"
    echo "[x32-qemu] Running depmod -b ${BASE_DIR} ${KREL_NAME}..."
    PATH="/usr/sbin:/sbin:${PATH}" depmod -b "${BASE_DIR}" "${KREL_NAME}"
  fi
  [[ -f "${MOD_DIR}/modules.dep" ]] || { echo "ERROR: modules.dep missing in ${MOD_DIR}" >&2; exit 1; }

  # Resolve all transitive module dependencies in topological load order from modules.dep
  # (e.g., 9p -> fscache + netfs + 9pnet -> 9pnet_virtio; ext4 -> jbd2 + mbcache + crc16 + libcrc32c + crc32c_generic).
  ROOT_MODS=(virtio_pci virtio_blk ext4 9pnet_virtio 9p crc32c_generic)
  RESOLVED_FILES="$(python3 - "${MOD_DIR}" "${ROOT_MODS[@]}" <<'PY_EOF'
import os, sys

mod_dir = sys.argv[1]
roots = sys.argv[2:]
dep_file = os.path.join(mod_dir, "modules.dep")
deps = {}
by_name = {}

if os.path.exists(dep_file):
    with open(dep_file) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            vs = [x.strip() for x in v.strip().split() if x.strip()]
            deps[k] = vs
            base = os.path.basename(k)
            for suf in (".ko.zst", ".ko.xz", ".ko.gz", ".ko"):
                if base.endswith(suf):
                    base = base[:-len(suf)]
                    break
            by_name[base] = k
            by_name[base.replace("-", "_")] = k

ordered = []
visited = set()

def visit(rel_path):
    if rel_path in visited:
        return
    visited.add(rel_path)
    for d in deps.get(rel_path, []):
        visit(d)
    ordered.append(rel_path)

for r in roots:
    key = by_name.get(r) or by_name.get(r.replace("-", "_"))
    if key:
        visit(key)

for rel in ordered:
    full = os.path.join(mod_dir, rel)
    if os.path.exists(full):
        print(full)
PY_EOF
  )"
  LOAD_LIST=()
  while IFS= read -r found; do
    [[ -n "${found}" ]] || continue
    base="$(basename "${found}")"
    m="${base%%.ko*}"
    dst="${IR}/lib/modules/${m}.ko"
    case "${found}" in
      *.zst) zstd -d -q -c "${found}" > "${dst}" ;;
      *.xz)  xz -d -c "${found}" > "${dst}" ;;
      *.gz)  gzip -d -c "${found}" > "${dst}" ;;
      *)     cp "${found}" "${dst}" ;;
    esac
    LOAD_LIST+=("${m}.ko")
  done <<< "${RESOLVED_FILES}"
  echo "[x32-qemu] Initramfs modules (${#LOAD_LIST[@]}): ${LOAD_LIST[*]}"
  [[ ${#LOAD_LIST[@]} -gt 0 ]] || { echo "ERROR: Failed to resolve any initramfs kernel modules!" >&2; exit 1; } 

  cat > "${IR}/init" <<'INIT_EOF'
#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
INIT_EOF
  for ko in "${LOAD_LIST[@]}"; do
    echo "insmod /lib/modules/${ko} || echo \"[initramfs] WARN: insmod ${ko} failed\"" >> "${IR}/init"
  done
  cat >> "${IR}/init" <<'INIT_EOF'
for i in 1 2 3 4 5 6 7 8 9 10; do
  [ -b /dev/vda ] && break
  sleep 0.2
done
mount -t ext4 /dev/vda /mnt || {
  echo "[initramfs] ERROR: failed to mount /dev/vda"
  ls -la /dev
  poweroff -f
}
exec switch_root /mnt /sbin/vm-init
INIT_EOF
  chmod +x "${IR}/init"
  ( cd "${IR}" && find . | cpio -H newc -o --quiet | gzip -1 > "${INITRD}" )
  rm -rf "${IR}" "${VM_DIR}/kernel"
fi

# ---------------------------------------------------------------------------
# 3. Export Gentoo x32 Docker image into sparse ext4 rootfs image
# ---------------------------------------------------------------------------
ROOTFS_IMG="${VM_DIR}/rootfs.img"
if [[ ! -f "${ROOTFS_IMG}" ]]; then
  echo "[x32-qemu] Pulling and exporting ${IMAGE} into ext4 rootfs..."
  df -h / "${VM_DIR}" || true
  ROOTFS_DIR="${VM_DIR}/rootfs"
  sudo rm -rf "${ROOTFS_DIR}"
  mkdir -p "${ROOTFS_DIR}"

  docker pull -q "${IMAGE}"
  CID="$(docker create "${IMAGE}" /bin/true)"
  trap 'docker rm -f "${CID}" >/dev/null 2>&1 || true' EXIT
  docker export "${CID}" | sudo tar -xf - -C "${ROOTFS_DIR}"
  docker rm -f "${CID}" >/dev/null 2>&1 || true
  trap - EXIT

  # Reclaim Docker image layers immediately before creating rootfs.img!
  docker rmi -f "${IMAGE}" >/dev/null 2>&1 || true
  docker system prune -af >/dev/null 2>&1 || true

  sudo mkdir -p "${ROOTFS_DIR}/cork" "${ROOTFS_DIR}/proc" "${ROOTFS_DIR}/sys" "${ROOTFS_DIR}/dev" "${ROOTFS_DIR}/tmp" "${ROOTFS_DIR}/run"
  printf 'nameserver 10.0.2.3\nnameserver 8.8.8.8\n' | sudo tee "${ROOTFS_DIR}/etc/resolv.conf" >/dev/null

  sudo tee "${ROOTFS_DIR}/sbin/vm-init" >/dev/null <<'VMINIT_EOF'
#!/bin/bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /tmp /run /cork
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true
chmod 1777 /tmp /dev/shm

# Standard /dev/fd and /dev/std* symlinks (required by fs-readfile-pipe / realpath-pipe tests)
ln -sfn /proc/self/fd /dev/fd 2>/dev/null || true
ln -sfn /proc/self/fd/0 /dev/stdin 2>/dev/null || true
ln -sfn /proc/self/fd/1 /dev/stdout 2>/dev/null || true
ln -sfn /proc/self/fd/2 /dev/stderr 2>/dev/null || true

# Deterministic localhost resolution without systemd-resolved (libnss_resolve)
cat > /etc/hosts <<'HOSTS_EOF'
127.0.0.1 localhost
::1 localhost ip6-localhost ip6-loopback
HOSTS_EOF
cat > /etc/nsswitch.conf <<'NSS_EOF'
passwd: files
group: files
shadow: files
hosts: files dns
networks: files
protocols: files
services: files
ethers: files
rpc: files
NSS_EOF

# Bring up loopback interface for localhost TCP/UDP/TLS/HTTP2/QUIC tests
if command -v ip >/dev/null 2>&1; then
  ip link set lo up 2>/dev/null || true
  ip addr add 127.0.0.1/8 dev lo 2>/dev/null || true
  ip -6 addr add ::1/128 dev lo 2>/dev/null || true
elif command -v ifconfig >/dev/null 2>&1; then
  ifconfig lo 127.0.0.1 up 2>/dev/null || true
fi

mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576,cache=loose hostshare /cork
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[vm-init] ERROR: failed to mount 9p hostshare (rc=$rc)"
  sync
  poweroff -f
fi

cd /cork
set +e
bash /cork/.x32-ci-guest.sh
rc=$?
echo "$rc" > /cork/.x32-ci-exit
sync
umount /cork 2>/dev/null || true
sync
echo "[vm-init] Guest finished with exit code $rc; powering off."
echo o > /proc/sysrq-trigger 2>/dev/null || poweroff -f
sleep 2
poweroff -f
VMINIT_EOF
  sudo chmod +x "${ROOTFS_DIR}/sbin/vm-init"

  echo "[x32-qemu] Creating sparse 16G ext4 image..."
  truncate -s 16G "${ROOTFS_IMG}"
  sudo /sbin/mke2fs -q -t ext4 -d "${ROOTFS_DIR}" -F "${ROOTFS_IMG}"
  sudo chown "$(id -u):$(id -g)" "${ROOTFS_IMG}"
  sudo rm -rf "${ROOTFS_DIR}"
  df -h / "${VM_DIR}" || true
fi

# ---------------------------------------------------------------------------
# 4. Copy guest script into repo root & boot QEMU
# ---------------------------------------------------------------------------
cp "${GUEST_SCRIPT}" "${REPO_ROOT}/.x32-ci-guest.sh"
chmod +x "${REPO_ROOT}/.x32-ci-guest.sh"
rm -f "${REPO_ROOT}/.x32-ci-exit"

if [[ -e /dev/kvm && ! ( -r /dev/kvm && -w /dev/kvm ) ]]; then
  sudo chmod 666 /dev/kvm 2>/dev/null || true
fi
ACCEL_ARGS=(-accel tcg -cpu max)
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
  ACCEL_ARGS=(-enable-kvm -cpu host)
  echo "[x32-qemu] KVM acceleration enabled!"
else
  echo "[x32-qemu] /dev/kvm unavailable; using TCG software emulation."
fi

echo "[x32-qemu] Booting Gentoo x32 VM (${VM_CPUS} vCPUs, ${VM_MEM} RAM)..."
qemu-system-x86_64 \
  "${ACCEL_ARGS[@]}" \
  -m "${VM_MEM}" \
  -smp "${VM_CPUS}" \
  -kernel "${VMLINUZ}" \
  -initrd "${INITRD}" \
  -append "console=ttyS0 syscall.x32=y root=/dev/vda rw panic=1 quiet" \
  -drive "file=${ROOTFS_IMG},format=raw,if=virtio" \
  -snapshot \
  -virtfs "local,path=${REPO_ROOT},mount_tag=hostshare,security_model=none,id=hostshare" \
  -nographic \
  -no-reboot

if [[ ! -f "${REPO_ROOT}/.x32-ci-exit" ]]; then
  echo "[x32-qemu] ERROR: Guest VM exited without writing .x32-ci-exit" >&2
  rm -f "${REPO_ROOT}/.x32-ci-guest.sh"
  exit 1
fi

GUEST_RC="$(cat "${REPO_ROOT}/.x32-ci-exit")"
rm -f "${REPO_ROOT}/.x32-ci-guest.sh" "${REPO_ROOT}/.x32-ci-exit"
echo "[x32-qemu] Guest exit code: ${GUEST_RC}"
exit "${GUEST_RC}"
