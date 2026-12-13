using System;
using System.Reflection;
using System.Windows;

namespace DflPtWebUi.Launcher
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            Application application = null;
            try
            {
                LauncherInstallation.Initialize();
                int? applyUpdateResult = LauncherSelfUpdater.TryRunApplyUpdate(args);
                if (applyUpdateResult.HasValue)
                {
                    return applyUpdateResult.Value;
                }
                application = new Application();
                application.ShutdownMode = ShutdownMode.OnExplicitShutdown;
                if (!LauncherSelfUpdater.ShouldSkipStartupCheck(args) &&
                    LauncherSelfUpdater.CheckAtStartup())
                {
                    application.Shutdown();
                    return 0;
                }
                if (!WebView2RuntimeBootstrapper.EnsureInstalled())
                {
                    application.Shutdown();
                    return 2;
                }
                PayloadRuntime runtime = PayloadRuntime.Prepare();
                return RunApplication(application, runtime);
            }
            catch (Exception error)
            {
                Exception detail = Unwrap(error);
                try { new LogBuffer().Add("startup", detail.ToString(), "error"); } catch { }
                if (application != null)
                {
                    application.Shutdown();
                }
                // Let the waiting helper restore the previous executable before displaying errors.
                if (LauncherSelfUpdater.IsReplacementStartup(args)) return 1;
                MessageBox.Show(
                    detail.Message,
                    LauncherConstants.ProductName,
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
                return 1;
            }
        }

        private static int RunApplication(Application application, PayloadRuntime runtime)
        {
            if (application == null)
            {
                throw new ArgumentNullException("application");
            }
            if (runtime == null)
            {
                throw new ArgumentNullException("runtime");
            }
            Type windowType = Assembly.GetExecutingAssembly().GetType(
                "DflPtWebUi.Launcher.MainWindow",
                true,
                false);
            Window window = Activator.CreateInstance(windowType) as Window;
            if (window == null)
            {
                throw new InvalidOperationException("无法创建启动器主窗口。");
            }

            application.ShutdownMode = ShutdownMode.OnMainWindowClose;
            application.Run(window);
            return 0;
        }

        private static Exception Unwrap(Exception error)
        {
            Exception current = error;
            while (current is TargetInvocationException && current.InnerException != null)
            {
                current = current.InnerException;
            }
            return current;
        }
    }
}
