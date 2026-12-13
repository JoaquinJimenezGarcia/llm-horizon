/*
 * Horizon.app Mach-O entry point.
 *
 * Stays as the running process image (no exec → python) so
 * NSBundle.mainBundle().bundleIdentifier() resolves to the .app's
 * CFBundleIdentifier. Required for macOS 26 Control Center to host
 * NSStatusItem extras.
 */
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <Python.h>

static void die(const char *msg) {
    fprintf(stderr, "[horizon.launcher] %s\n", msg);
    fflush(stderr);
    exit(1);
}

static void strip_last_component(char *path) {
    char *slash = strrchr(path, '/');
    if (slash == NULL || slash == path) {
        die("strip_last_component failed");
    }
    *slash = '\0';
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;

    char exe[PATH_MAX];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        die("_NSGetExecutablePath failed");
    }
    char resolved[PATH_MAX];
    if (realpath(exe, resolved) == NULL) {
        strncpy(resolved, exe, sizeof(resolved) - 1);
        resolved[sizeof(resolved) - 1] = '\0';
    }

    /* .../Contents/MacOS/Horizon → .../Contents */
    char contents_dir[PATH_MAX];
    strncpy(contents_dir, resolved, sizeof(contents_dir) - 1);
    contents_dir[sizeof(contents_dir) - 1] = '\0';
    strip_last_component(contents_dir); /* MacOS */
    strip_last_component(contents_dir); /* Contents */

    char python_home[PATH_MAX];
    char app_packages[PATH_MAX];
    snprintf(python_home, sizeof(python_home), "%s/Resources/python", contents_dir);
    snprintf(app_packages, sizeof(app_packages), "%s/Resources/app-packages", contents_dir);

    fprintf(stderr, "[horizon.launcher] exe=%s\n", resolved);
    fprintf(stderr, "[horizon.launcher] PYTHONHOME=%s\n", python_home);
    fprintf(stderr, "[horizon.launcher] app-packages=%s\n", app_packages);
    fflush(stderr);

    wchar_t *program = Py_DecodeLocale(resolved, NULL);
    wchar_t *home_w = Py_DecodeLocale(python_home, NULL);
    wchar_t *packages_w = Py_DecodeLocale(app_packages, NULL);
    wchar_t *module_w = Py_DecodeLocale("horizon.macos", NULL);
    if (program == NULL || home_w == NULL || packages_w == NULL || module_w == NULL) {
        die("Py_DecodeLocale failed");
    }

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.install_signal_handlers = 1;
    config.user_site_directory = 0;
    config.site_import = 1;

    status = PyConfig_SetString(&config, &config.program_name, program);
    if (PyStatus_Exception(status)) {
        die("PyConfig_SetString(program_name) failed");
    }
    status = PyConfig_SetString(&config, &config.home, home_w);
    if (PyStatus_Exception(status)) {
        die("PyConfig_SetString(home) failed");
    }
    status = PyConfig_SetString(&config, &config.pythonpath_env, packages_w);
    if (PyStatus_Exception(status)) {
        die("PyConfig_SetString(pythonpath_env) failed");
    }
    status = PyConfig_SetString(&config, &config.run_module, module_w);
    if (PyStatus_Exception(status)) {
        die("PyConfig_SetString(run_module) failed");
    }

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        fprintf(stderr, "[horizon.launcher] Py_InitializeFromConfig failed\n");
        if (status.err_msg != NULL) {
            fprintf(stderr, "[horizon.launcher] %s\n", status.err_msg);
        }
        exit(1);
    }

    int rc = Py_RunMain();
    if (Py_FinalizeEx() < 0) {
        rc = 120;
    }

    PyMem_RawFree(program);
    PyMem_RawFree(home_w);
    PyMem_RawFree(packages_w);
    PyMem_RawFree(module_w);
    return rc;
}
