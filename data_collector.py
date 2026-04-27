"""
data_collector.py
Collects real-time OS metrics using psutil.
"""
import psutil
import platform
import datetime


def get_cpu_metrics():
    cpu_percent = psutil.cpu_percent(interval=0.5)
    cpu_freq = psutil.cpu_freq()
    cpu_count = psutil.cpu_count(logical=True)
    try:
        load_avg = psutil.getloadavg()
    except Exception:
        load_avg = (0, 0, 0)
    return {
        "cpu_percent": cpu_percent,
        "cpu_freq_mhz": round(cpu_freq.current, 2) if cpu_freq else 0,
        "cpu_count": cpu_count,
        "load_avg_1m": round(load_avg[0], 2),
        "load_avg_5m": round(load_avg[1], 2),
        "load_avg_15m": round(load_avg[2], 2),
    }


def get_memory_metrics():
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return {
        "mem_total_gb": round(vm.total / (1024 ** 3), 2),
        "mem_used_gb": round(vm.used / (1024 ** 3), 2),
        "mem_percent": vm.percent,
        "swap_percent": swap.percent,
    }


def get_disk_metrics():
    try:
        disk = psutil.disk_usage("/")
        io = psutil.disk_io_counters()
        return {
            "disk_percent": disk.percent,
            "disk_total_gb": round(disk.total / (1024 ** 3), 2),
            "disk_used_gb": round(disk.used / (1024 ** 3), 2),
            "disk_read_mb": round(io.read_bytes / (1024 ** 2), 2) if io else 0,
            "disk_write_mb": round(io.write_bytes / (1024 ** 2), 2) if io else 0,
        }
    except Exception:
        return {"disk_percent": 0, "disk_total_gb": 0, "disk_used_gb": 0,
                "disk_read_mb": 0, "disk_write_mb": 0}


def get_network_metrics():
    try:
        net = psutil.net_io_counters()
        connections = len(psutil.net_connections(kind="inet"))
        return {
            "net_bytes_sent_mb": round(net.bytes_sent / (1024 ** 2), 2),
            "net_bytes_recv_mb": round(net.bytes_recv / (1024 ** 2), 2),
            "net_packets_sent": net.packets_sent,
            "net_packets_recv": net.packets_recv,
            "active_connections": connections,
        }
    except Exception:
        return {"net_bytes_sent_mb": 0, "net_bytes_recv_mb": 0,
                "net_packets_sent": 0, "net_packets_recv": 0, "active_connections": 0}


def get_process_metrics():
    try:
        procs = list(psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent", "status"]))
        running = sum(1 for p in procs if p.info.get("status") == "running")
        sleeping = sum(1 for p in procs if p.info.get("status") == "sleeping")
        top_cpu = sorted(procs, key=lambda p: p.info.get("cpu_percent") or 0, reverse=True)[:5]
        top_cpu_list = [{"name": p.info["name"], "cpu": round(p.info.get("cpu_percent") or 0, 1)} for p in top_cpu]
        return {
            "total_processes": len(procs),
            "running_processes": running,
            "sleeping_processes": sleeping,
            "top_cpu_processes": top_cpu_list,
        }
    except Exception:
        return {"total_processes": 0, "running_processes": 0,
                "sleeping_processes": 0, "top_cpu_processes": []}


def collect_all_metrics():
    ts = datetime.datetime.now().isoformat()
    metrics = {"timestamp": ts}
    metrics.update(get_cpu_metrics())
    metrics.update(get_memory_metrics())
    metrics.update(get_disk_metrics())
    metrics.update(get_network_metrics())
    proc = get_process_metrics()
    metrics["total_processes"] = proc["total_processes"]
    metrics["running_processes"] = proc["running_processes"]
    metrics["sleeping_processes"] = proc["sleeping_processes"]
    metrics["top_cpu_processes"] = proc["top_cpu_processes"]
    metrics["system"] = platform.system()
    metrics["hostname"] = platform.node()
    return metrics
