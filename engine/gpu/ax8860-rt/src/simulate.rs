//! The simulator as the driver of a process.

use crate::driver::{API, Api};
use std::ffi::c_void;

type Ptr = *mut c_void;

/// Routes driver calls to an in-process simulator server.
pub fn simulate() {
    API.get_or_init(|| {
        use npu_client::{interpreter as npu, sys};
        let listener = std::net::TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("bind simulator: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("simulator addr: {e}"))?;
        // SAFETY: set once before the client connects.
        unsafe { std::env::set_var("NPU_SIM_SERVER", addr.to_string()) };
        std::thread::spawn(move || {
            let _ = npu_sim::server::serve(&listener, None);
        });
        Api::load(&|name| {
            Some(match name {
                "AX_SYS_Init" => sys::AX_SYS_Init as *const () as Ptr,
                "AX_SYS_Deinit" => sys::AX_SYS_Deinit as *const () as Ptr,
                "AX_SYS_MemAlloc" => sys::AX_SYS_MemAlloc as *const () as Ptr,
                "AX_SYS_MemAllocCached" => sys::AX_SYS_MemAllocCached as *const () as Ptr,
                "AX_SYS_MemFree" => sys::AX_SYS_MemFree as *const () as Ptr,
                "AX_SYS_MflushCache" => sys::AX_SYS_MflushCache as *const () as Ptr,
                "AX_SYS_MinvalidateCache" => sys::AX_SYS_MinvalidateCache as *const () as Ptr,
                "AX_NPU_Init_with_attr" => npu::AX_NPU_Init_with_attr as *const () as Ptr,
                "AX_NPU_Create_handle" => npu::AX_NPU_Create_handle as *const () as Ptr,
                "AX_NPU_Destroy_handle" => npu::AX_NPU_Destroy_handle as *const () as Ptr,
                "AX_NPU_Get_io_info" => npu::AX_NPU_Get_io_info as *const () as Ptr,
                "AX_NPU_Create_stream" => npu::AX_NPU_Create_stream as *const () as Ptr,
                "AX_NPU_Destroy_stream" => npu::AX_NPU_Destroy_stream as *const () as Ptr,
                "AX_NPU_Create_task" => npu::AX_NPU_Create_task as *const () as Ptr,
                "AX_NPU_Cancel_task" => npu::AX_NPU_Cancel_task as *const () as Ptr,
                _ => return None,
            })
        })
    })
    .as_ref()
    .expect("simulator driver initialized");
}
