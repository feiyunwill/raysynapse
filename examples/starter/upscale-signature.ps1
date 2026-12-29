# SPDX-License-Identifier: MIT
# Offline trust verification. The file arrives through the environment, never as
# PowerShell source. No network trust retrieval, UI, DLL load or vendor execution.
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class UpscaleTrust {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct FileInfo {
        public uint size;
        [MarshalAs(UnmanagedType.LPWStr)] public string path;
        public IntPtr handle, subject;
    }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct TrustData {
        public uint size;
        public IntPtr policy, sip;
        public uint ui, revocation, choice;
        public IntPtr file;
        public uint action;
        public IntPtr state, url;
        public uint flags, context;
        public IntPtr settings;
    }
    [DllImport("wintrust.dll", ExactSpelling = true)]
    static extern int WinVerifyTrust(IntPtr window, ref Guid action, ref TrustData data);
    public static bool Verify(string path) {
        var file = new FileInfo { size = (uint)Marshal.SizeOf(typeof(FileInfo)), path = path };
        var memory = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(FileInfo)));
        Marshal.StructureToPtr(file, memory, false);
        var data = new TrustData { size = (uint)Marshal.SizeOf(typeof(TrustData)), ui = 2,
            choice = 1, file = memory, action = 1, flags = 0x1000 };
        var policy = new Guid("00AAC56B-CD44-11d0-8CC2-00C04FC295EE");
        try { return WinVerifyTrust(new IntPtr(-1), ref policy, ref data) == 0; }
        finally {
            data.action = 2;
            WinVerifyTrust(new IntPtr(-1), ref policy, ref data);
            Marshal.DestroyStructure(memory, typeof(FileInfo));
            Marshal.FreeHGlobal(memory);
        }
    }
}
'@
$file = [System.IO.Path]::GetFullPath($env:RAYSYNAPSE_UPSCALE_VERIFY_FILE)
$drive = [System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($file))
if ($drive.DriveType -ne [System.IO.DriveType]::Fixed) { throw 'Runtime must be on a local fixed drive.' }
$item = Get-Item -LiteralPath $file -Force
if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Runtime file is a reparse point.' }
for ($at = $item.Directory; $null -ne $at; $at = $at.Parent) {
    if (($at.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Runtime path contains a reparse point.' }
}
$trusted = [UpscaleTrust]::Verify($file)
$signer = ''
if ($trusted) {
    $certificate = [System.Security.Cryptography.X509Certificates.X509Certificate2]::new([System.Security.Cryptography.X509Certificates.X509Certificate]::CreateFromSignedFile($file))
    try { $signer = $certificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false) }
    finally { $certificate.Dispose() }
}
$info = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($file)
$version = '{0}.{1}.{2}.{3}' -f $info.FileMajorPart, $info.FileMinorPart, $info.FileBuildPart, $info.FilePrivatePart
[ordered]@{ trusted = $trusted; signer = $signer; version = $version } | ConvertTo-Json -Compress
