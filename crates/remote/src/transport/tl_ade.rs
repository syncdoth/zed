use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use anyhow::{Context as _, Result, anyhow, bail};
use async_trait::async_trait;
use collections::HashMap;
use futures::channel::mpsc::{Sender, UnboundedReceiver, UnboundedSender};
use gpui::{App, AppContext as _, AsyncApp, Task};
use parking_lot::Mutex;
use release_channel::{AppCommitSha, AppVersion, ReleaseChannel};
use semver::Version as SemanticVersion;
use util::{
    command::Stdio,
    paths::{PathStyle, RemotePathBuf},
    rel_path::RelPath,
};

use rpc::proto::Envelope;

use crate::{
    RemoteArch, RemoteClientDelegate, RemoteConnection, RemoteConnectionOptions, RemoteOs,
    RemotePlatform,
    remote_client::{CommandTemplate, Interactive},
};

use super::{parse_os_version, parse_platform, parse_shell};

const DEFAULT_TL_ADE_COMMAND: &str = "tl-ade";
const DEFAULT_REMOTE_HOME: &str = "/home/developer";

fn default_tl_ade_command() -> String {
    DEFAULT_TL_ADE_COMMAND.to_string()
}

#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct TlAdeConnectionOptions {
    pub owner: String,
    #[serde(default = "default_tl_ade_command")]
    pub command: String,
}

impl TlAdeConnectionOptions {
    pub fn new(owner: impl Into<String>) -> Self {
        Self {
            owner: owner.into(),
            command: default_tl_ade_command(),
        }
    }
}

impl Default for TlAdeConnectionOptions {
    fn default() -> Self {
        Self::new(String::new())
    }
}

pub(crate) struct TlAdeRemoteConnection {
    proxy_process: Mutex<Option<u32>>,
    killed: AtomicBool,
    remote_home: String,
    remote_binary_relpath: Option<Arc<RelPath>>,
    connection_options: TlAdeConnectionOptions,
    remote_platform: RemotePlatform,
    os_version: Option<String>,
    shell: String,
}

impl TlAdeRemoteConnection {
    pub async fn new(
        connection_options: TlAdeConnectionOptions,
        delegate: Arc<dyn RemoteClientDelegate>,
        cx: &mut AsyncApp,
    ) -> Result<Self> {
        anyhow::ensure!(
            !connection_options.owner.is_empty(),
            "tl-ade owner alias cannot be empty"
        );
        anyhow::ensure!(
            !connection_options.command.is_empty(),
            "tl-ade command cannot be empty"
        );

        let mut this = Self {
            proxy_process: Mutex::new(None),
            killed: AtomicBool::new(false),
            remote_home: DEFAULT_REMOTE_HOME.to_string(),
            remote_binary_relpath: None,
            connection_options,
            remote_platform: RemotePlatform {
                os: RemoteOs::Linux,
                arch: RemoteArch::X86_64,
            },
            os_version: None,
            shell: "/bin/sh".to_string(),
        };

        let (release_channel, version, commit) = cx.update(|cx| {
            (
                ReleaseChannel::global(cx),
                AppVersion::global(cx),
                AppCommitSha::try_global(cx),
            )
        });

        let uname = this
            .run_tl_ade_exec("uname", &["-sm".to_string()], None)
            .await?;
        this.remote_platform = parse_platform(&uname)?;
        log::info!(
            "tl-ade remote platform discovered: {:?}",
            this.remote_platform
        );

        this.os_version = this.discover_os_version().await;
        log::info!("tl-ade remote OS version discovered: {:?}", this.os_version);

        let shell = match this
            .run_tl_ade_exec("printenv", &["SHELL".to_string()], None)
            .await
        {
            Ok(shell) => shell,
            Err(error) => {
                log::warn!("failed to determine tl-ade remote shell: {error:#}");
                String::new()
            }
        };
        this.shell = parse_shell(&shell, "/bin/sh");
        log::info!("tl-ade remote shell discovered: {}", this.shell);

        let home = match this
            .run_tl_ade_exec("printenv", &["HOME".to_string()], None)
            .await
        {
            Ok(home) => home,
            Err(error) => {
                log::warn!("failed to determine tl-ade remote home: {error:#}");
                String::new()
            }
        };
        if !home.trim().is_empty() {
            this.remote_home = home.trim().to_string();
        }

        this.remote_binary_relpath = Some(
            this.ensure_server_binary(&delegate, release_channel, version, commit, cx)
                .await?,
        );

        Ok(this)
    }

    fn new_exec_command(
        &self,
        program: Option<&str>,
        args: &[String],
        env: &HashMap<String, String>,
        working_dir: Option<&str>,
        interactive: Interactive,
    ) -> CommandTemplate {
        let mut command_args = vec![
            "sandbox".to_string(),
            "exec".to_string(),
            "--name".to_string(),
            self.connection_options.owner.clone(),
        ];
        if let Some(working_dir) = working_dir {
            command_args.push("--cwd".to_string());
            command_args.push(working_dir.to_string());
        }

        let mut environment = env.iter().collect::<Vec<_>>();
        environment.sort_unstable_by_key(|(key, _)| *key);
        for (key, value) in environment {
            command_args.push("--env".to_string());
            command_args.push(format!("{key}={value}"));
        }

        if interactive == Interactive::Yes {
            command_args.push("--tty".to_string());
        }

        command_args.push("--".to_string());
        if let Some(program) = program {
            command_args.push(program.to_string());
            command_args.extend(args.iter().cloned());
        } else {
            command_args.push(self.shell.clone());
            command_args.push("-l".to_string());
        }

        CommandTemplate {
            program: self.connection_options.command.clone(),
            args: command_args,
            env: HashMap::default(),
        }
    }

    fn proxy_command_template(&self, identifier: &str, reconnect: bool) -> Result<CommandTemplate> {
        let remote_binary_relpath = self
            .remote_binary_relpath
            .as_ref()
            .context("remote server binary path is not set")?;
        let binary = self.absolute_remote_path(&format!(
            "{}/{}",
            self.remote_home.trim_end_matches('/'),
            remote_binary_relpath.as_unix_str()
        ))?;

        let mut args = vec![
            "sandbox".to_string(),
            "proxy".to_string(),
            "--name".to_string(),
            self.connection_options.owner.clone(),
            "--binary".to_string(),
            binary,
            "--identifier".to_string(),
            identifier.to_string(),
        ];
        if reconnect {
            args.push("--reconnect".to_string());
        }
        Ok(CommandTemplate {
            program: self.connection_options.command.clone(),
            args,
            env: HashMap::default(),
        })
    }

    async fn run_tl_ade_exec(
        &self,
        program: &str,
        args: &[String],
        working_dir: Option<&str>,
    ) -> Result<String> {
        let template = self.new_exec_command(
            Some(program),
            args,
            &HashMap::default(),
            working_dir,
            Interactive::No,
        );
        let mut command = util::command::new_command(&template.program);
        command
            .args(&template.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = command
            .output()
            .await
            .with_context(|| format!("failed to run {}", template.program))?;
        anyhow::ensure!(
            output.status.success(),
            "tl-ade command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        String::from_utf8(output.stdout).context("tl-ade command returned non-UTF-8 output")
    }

    async fn discover_os_version(&self) -> Option<String> {
        let (program, args) = super::os_version_command(self.remote_platform.os);
        let args = args
            .iter()
            .map(|arg| (*arg).to_string())
            .collect::<Vec<_>>();
        match self.run_tl_ade_exec(program, &args, None).await {
            Ok(output) => parse_os_version(self.remote_platform.os, &output),
            Err(error) => {
                log::warn!("failed to determine tl-ade remote OS version: {error:#}");
                None
            }
        }
    }

    async fn ensure_server_binary(
        &self,
        delegate: &Arc<dyn RemoteClientDelegate>,
        release_channel: ReleaseChannel,
        version: SemanticVersion,
        commit: Option<AppCommitSha>,
        cx: &mut AsyncApp,
    ) -> Result<Arc<RelPath>> {
        let version_string = match release_channel {
            ReleaseChannel::Nightly => {
                let commit = commit.map(|commit| commit.full()).unwrap_or_default();
                format!("{version}-{commit}")
            }
            ReleaseChannel::Dev => "build".to_string(),
            _ => version.to_string(),
        };
        let binary_name = format!(
            "zed-remote-server-{}-{version_string}",
            release_channel.dev_name()
        );
        let binary_name = RelPath::from_unix_str(&binary_name).context("invalid server name")?;
        let remote_binary_relpath = paths::remote_server_dir_relative().join(binary_name);
        let destination = self.remote_path_for_relative(&remote_binary_relpath);

        self.run_tl_ade_exec(
            "mkdir",
            &[
                "-p".to_string(),
                self.remote_path_for_relative(paths::remote_server_dir_relative()),
            ],
            None,
        )
        .await
        .context("creating remote server directory")?;

        let binary_exists = self
            .run_tl_ade_exec(&destination, &["version".to_string()], None)
            .await
            .is_ok();

        #[cfg(any(debug_assertions, feature = "build-remote-server-binary"))]
        if let Some(remote_server_path) = super::build_remote_server_from_source(
            &self.remote_platform,
            delegate.as_ref(),
            binary_exists,
            cx,
        )
        .await?
        {
            let file_name = remote_server_path
                .file_name()
                .and_then(|file_name| file_name.to_str())
                .context("remote server binary path is not valid UTF-8")?;
            let temporary = paths::remote_server_dir_relative().join(
                RelPath::from_unix_str(&format!("download-{}-{file_name}", std::process::id()))
                    .context("invalid temporary server path")?,
            );
            self.upload_local_server_binary(&remote_server_path, &temporary, delegate, cx)
                .await?;
            self.extract_server_binary(&destination, &temporary, delegate, cx)
                .await?;
            return Ok(remote_binary_relpath.into_arc());
        }

        if binary_exists {
            return Ok(remote_binary_relpath.into_arc());
        }

        let wanted_version = cx.update(|cx| match release_channel {
            ReleaseChannel::Nightly => Ok(None),
            ReleaseChannel::Dev => {
                bail!(
                    "ZED_BUILD_REMOTE_SERVER is not set and no remote server exists at ({destination})"
                )
            }
            _ => Ok(Some(AppVersion::global(cx))),
        })?;

        let temporary_gz = paths::remote_server_dir_relative().join(
            RelPath::from_unix_str(&format!("{binary_name}-download-{}.gz", std::process::id()))
                .context("invalid temporary compressed server path")?,
        );

        if let Some(url) = delegate
            .get_download_url(
                self.remote_platform,
                release_channel,
                wanted_version.clone(),
                cx,
            )
            .await?
        {
            match self
                .download_binary_on_server(&url, &temporary_gz, delegate, cx)
                .await
            {
                Ok(()) => {
                    self.extract_server_binary(&destination, &temporary_gz, delegate, cx)
                        .await
                        .context("extracting remote server binary")?;
                    return Ok(binary_name.into_arc());
                }
                Err(error) => {
                    log::error!(
                        "failed to download remote server in tl-ade sandbox, retrying with local upload: {error:#}"
                    );
                }
            }
        }

        let source = delegate
            .download_server_binary_locally(
                self.remote_platform,
                release_channel,
                wanted_version,
                cx,
            )
            .await
            .context("downloading remote server binary locally")?;
        self.upload_local_server_binary(&source, &temporary_gz, delegate, cx)
            .await
            .context("uploading remote server binary")?;
        self.extract_server_binary(&destination, &temporary_gz, delegate, cx)
            .await
            .context("extracting remote server binary")?;
        Ok(remote_binary_relpath.into_arc())
    }

    async fn download_binary_on_server(
        &self,
        url: &str,
        temporary_path: &RelPath,
        delegate: &Arc<dyn RemoteClientDelegate>,
        cx: &mut AsyncApp,
    ) -> Result<()> {
        if let Some(parent) = temporary_path.parent() {
            self.run_tl_ade_exec(
                "mkdir",
                &["-p".to_string(), self.remote_path_for_relative(parent)],
                None,
            )
            .await?;
        }

        delegate.set_status(Some("Downloading remote development server on host"), cx);
        let destination = self.remote_path_for_relative(temporary_path);
        let curl_error = self
            .run_tl_ade_exec(
                "curl",
                &[
                    "-f".to_string(),
                    "-L".to_string(),
                    url.to_string(),
                    "-o".to_string(),
                    destination.clone(),
                ],
                None,
            )
            .await;
        if curl_error.is_ok() {
            return Ok(());
        }
        if self
            .run_tl_ade_exec("which", &["curl".to_string()], None)
            .await
            .is_ok()
        {
            return curl_error.map(|_| ());
        }

        log::info!("curl is not available in the tl-ade sandbox, trying wget");
        let wget_error = self
            .run_tl_ade_exec(
                "wget",
                &[url.to_string(), "-O".to_string(), destination],
                None,
            )
            .await;
        if wget_error.is_ok() {
            Ok(())
        } else if self
            .run_tl_ade_exec("which", &["wget".to_string()], None)
            .await
            .is_ok()
        {
            wget_error.map(|_| ())
        } else {
            bail!("neither curl nor wget is available in the tl-ade sandbox")
        }
    }

    async fn upload_local_server_binary(
        &self,
        source: &Path,
        temporary_path: &RelPath,
        delegate: &Arc<dyn RemoteClientDelegate>,
        cx: &mut AsyncApp,
    ) -> Result<()> {
        if let Some(parent) = temporary_path.parent() {
            self.run_tl_ade_exec(
                "mkdir",
                &["-p".to_string(), self.remote_path_for_relative(parent)],
                None,
            )
            .await?;
        }

        let metadata = smol::fs::metadata(source)
            .await
            .with_context(|| format!("failed to get metadata for {}", source.display()))?;
        let started_at = Instant::now();
        delegate.set_status(Some("Uploading remote development server"), cx);
        log::info!(
            "uploading remote development server to {:?} ({}kb)",
            temporary_path,
            metadata.len() / 1024
        );
        upload_with_tl_ade(
            self.connection_options.command.clone(),
            self.connection_options.owner.clone(),
            source.display().to_string(),
            self.remote_path_for_relative(temporary_path),
        )
        .await
        .context("failed to upload remote server binary")?;
        log::info!(
            "uploaded remote development server in {:?}",
            started_at.elapsed()
        );
        Ok(())
    }

    async fn extract_server_binary(
        &self,
        destination: &str,
        temporary_path: &RelPath,
        delegate: &Arc<dyn RemoteClientDelegate>,
        cx: &mut AsyncApp,
    ) -> Result<()> {
        delegate.set_status(Some("Extracting remote development server"), cx);
        let temporary_path = self.remote_path_for_relative(temporary_path);
        let uncompressed_path = if temporary_path.ends_with(".gz") {
            let uncompressed_path = temporary_path
                .strip_suffix(".gz")
                .context("compressed remote server path is missing its destination")?
                .to_string();
            self.run_tl_ade_exec("gunzip", &["-f".to_string(), temporary_path], None)
                .await?;
            uncompressed_path
        } else {
            temporary_path
        };
        self.run_tl_ade_exec(
            "chmod",
            &["755".to_string(), uncompressed_path.clone()],
            None,
        )
        .await?;
        self.run_tl_ade_exec("mv", &[uncompressed_path, destination.to_string()], None)
            .await?;
        Ok(())
    }

    fn remote_path_for_relative(&self, path: &RelPath) -> String {
        format!(
            "{}/{}",
            self.remote_home.trim_end_matches('/'),
            path.as_unix_str()
        )
    }

    fn absolute_remote_path(&self, path: &str) -> Result<String> {
        let path = RemotePathBuf::new(path.to_string(), PathStyle::Unix).to_string();
        if path == "~" {
            return Ok(self.remote_home.clone());
        }
        if path == "/~" {
            return Ok(self.remote_home.clone());
        }
        if let Some(path) = path.strip_prefix("/~/") {
            return Ok(format!(
                "{}/{}",
                self.remote_home.trim_end_matches('/'),
                path
            ));
        }
        if let Some(path) = path.strip_prefix("~/") {
            return Ok(format!(
                "{}/{}",
                self.remote_home.trim_end_matches('/'),
                path
            ));
        }
        if path.starts_with('/') {
            return Ok(path);
        }
        bail!("remote path must be absolute or begin with ~/: {path:?}")
    }

    fn kill_inner(&self) -> Result<()> {
        if let Some(pid) = self.proxy_process.lock().take() {
            util::command::new_command("kill")
                .arg(pid.to_string())
                .spawn()
                .context("failed to kill tl-ade proxy process")?;
        }
        Ok(())
    }
}

async fn upload_with_tl_ade(
    command_name: String,
    owner: String,
    source: String,
    destination: String,
) -> Result<()> {
    let mut command = util::command::new_command(command_name);
    command
        .args([
            "sandbox",
            "upload",
            "--name",
            &owner,
            "--source",
            &source,
            "--destination",
            &destination,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let output = command.output().await?;
    anyhow::ensure!(
        output.status.success(),
        "tl-ade upload failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

#[async_trait(?Send)]
impl RemoteConnection for TlAdeRemoteConnection {
    fn start_proxy(
        &self,
        unique_identifier: String,
        reconnect: bool,
        incoming_tx: UnboundedSender<Envelope>,
        outgoing_rx: UnboundedReceiver<Envelope>,
        connection_activity_tx: Sender<()>,
        delegate: Arc<dyn RemoteClientDelegate>,
        cx: &mut AsyncApp,
    ) -> Task<Result<i32>> {
        if let Err(error) = self.kill_inner() {
            return Task::ready(Err(error));
        }
        if self.killed.load(Ordering::Acquire) {
            return Task::ready(Err(anyhow!("tl-ade connection has been killed")));
        }

        delegate.set_status(Some("Starting proxy"), cx);
        let template = match self.proxy_command_template(&unique_identifier, reconnect) {
            Ok(template) => template,
            Err(error) => return Task::ready(Err(error)),
        };
        let mut command = util::command::new_command(&template.program);
        command
            .kill_on_drop(true)
            .args(&template.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                return Task::ready(Err(anyhow!(error).context("failed to start tl-ade proxy")));
            }
        };
        *self.proxy_process.lock() = Some(child.id());

        cx.spawn(async move |cx| {
            super::handle_rpc_messages_over_child_process_stdio(
                child,
                incoming_tx,
                outgoing_rx,
                connection_activity_tx,
                cx,
            )
            .await
            .and_then(|status| {
                if status != 0 {
                    bail!("tl-ade remote server exited with status {status}");
                }
                Ok(0)
            })
        })
    }

    fn upload_directory(
        &self,
        source: PathBuf,
        destination: RemotePathBuf,
        cx: &App,
    ) -> Task<Result<()>> {
        let destination = match self.absolute_remote_path(&destination.to_string()) {
            Ok(destination) => destination,
            Err(error) => return Task::ready(Err(error)),
        };
        let command = self.connection_options.command.clone();
        let owner = self.connection_options.owner.clone();
        cx.background_spawn(upload_with_tl_ade(
            command,
            owner,
            source.display().to_string(),
            destination,
        ))
    }

    async fn kill(&self) -> Result<()> {
        self.killed.store(true, Ordering::Release);
        self.kill_inner()
    }

    fn has_been_killed(&self) -> bool {
        self.killed.load(Ordering::Acquire)
    }

    fn build_command(
        &self,
        program: Option<String>,
        args: &[String],
        env: &HashMap<String, String>,
        working_dir: Option<String>,
        _port_forward: Option<(u16, String, u16)>,
        interactive: Interactive,
    ) -> Result<CommandTemplate> {
        let working_dir = working_dir
            .as_deref()
            .map(|path| self.absolute_remote_path(path))
            .transpose()?;
        Ok(self.new_exec_command(
            program.as_deref(),
            args,
            env,
            working_dir.as_deref(),
            interactive,
        ))
    }

    fn build_forward_ports_command(
        &self,
        _forwards: Vec<(u16, String, u16)>,
    ) -> Result<CommandTemplate> {
        bail!("remote port forwarding is not supported by tl-ade")
    }

    fn connection_options(&self) -> RemoteConnectionOptions {
        RemoteConnectionOptions::TlAde(self.connection_options.clone())
    }

    fn path_style(&self) -> PathStyle {
        PathStyle::Unix
    }

    fn remote_platform(&self) -> RemotePlatform {
        self.remote_platform
    }

    fn remote_os_version(&self) -> Option<String> {
        self.os_version.clone()
    }

    fn shell(&self) -> String {
        self.shell.clone()
    }

    fn default_system_shell(&self) -> String {
        "/bin/sh".to_string()
    }

    fn has_wsl_interop(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connection() -> TlAdeRemoteConnection {
        TlAdeRemoteConnection {
            proxy_process: Mutex::new(None),
            killed: AtomicBool::new(false),
            remote_home: "/home/developer".to_string(),
            remote_binary_relpath: Some(
                RelPath::from_unix_str(".zed_server/zed-remote-server-dev-build")
                    .expect("valid test path")
                    .into_arc(),
            ),
            connection_options: TlAdeConnectionOptions::new("sam-choi"),
            remote_platform: RemotePlatform {
                os: RemoteOs::Linux,
                arch: RemoteArch::X86_64,
            },
            os_version: None,
            shell: "/bin/bash".to_string(),
        }
    }

    #[test]
    fn builds_exec_command_without_shell_quoting() {
        let connection = connection();
        let mut env = HashMap::default();
        env.insert("A KEY".to_string(), "value 'with spaces'".to_string());
        let template = connection
            .build_command(
                Some("/bin/printf".to_string()),
                &["%s".to_string(), "hello world 'quoted'".to_string()],
                &env,
                Some("~/code/my project".to_string()),
                None,
                Interactive::No,
            )
            .expect("command should build");

        assert_eq!(template.program, "tl-ade");
        assert!(
            template
                .args
                .windows(2)
                .any(|args| { args == ["--cwd", "/home/developer/code/my project"] })
        );
        assert!(
            template
                .args
                .windows(2)
                .any(|args| args == ["--env", "A KEY=value 'with spaces'"])
        );
        assert!(
            template
                .args
                .windows(2)
                .any(|args| args == ["%s", "hello world 'quoted'"])
        );

        assert_eq!(
            connection
                .absolute_remote_path("/~/code/my project")
                .expect("home-relative remote path should expand"),
            "/home/developer/code/my project"
        );
    }

    #[test]
    fn interactive_exec_requests_a_tty() {
        let connection = connection();
        let template = connection
            .build_command(None, &[], &HashMap::default(), None, None, Interactive::Yes)
            .expect("command should build");
        assert!(template.args.contains(&"--tty".to_string()));
    }

    #[test]
    fn proxy_command_preserves_identifier_and_reconnect() {
        let connection = connection();
        let template = connection
            .proxy_command_template("zed identifier", true)
            .expect("command should build");
        assert_eq!(
            template.args,
            [
                "sandbox",
                "proxy",
                "--name",
                "sam-choi",
                "--binary",
                "/home/developer/.zed_server/zed-remote-server-dev-build",
                "--identifier",
                "zed identifier",
                "--reconnect",
            ]
        );
    }

    #[test]
    fn port_forwarding_is_explicitly_unsupported() {
        let connection = connection();
        let error = connection
            .build_forward_ports_command(vec![(1234, "127.0.0.1".to_string(), 1234)])
            .expect_err("tl-ade does not support port forwarding");
        assert!(error.to_string().contains("not supported"));
    }
}
