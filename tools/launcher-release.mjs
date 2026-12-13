// Local channel settings describe where to check. An update manifest describes
// an executable. Keep their version formats and validation separate.
const project = "LeoSasion/DFL-PT-WEBUI";
const endpoints = {
  LauncherUpdateManifestGitHub: "https://raw.githubusercontent.com/" + project + "/launcher-updates/launcher-update.json",
  LauncherUpdateManifestGitee: "https://gitee.com/" + project + "/raw/launcher-updates/launcher-update.json",
};

export function launcherVersionNumber(version) {
  if (typeof version !== "string" || !/^\d+\.\d+\.\d+(?:-preview)?$/.test(version)) {
    throw new Error("invalid local launcher version");
  }
  return version.replace(/-preview$/, "");
}

export function checkLauncherChannel(channel, launcherVersion, constants) {
  launcherVersionNumber(launcherVersion);
  if (channel?.schemaVersion !== 1 || channel.version !== launcherVersion || channel.enabled !== false
      || !Array.isArray(channel.sources) || channel.sources.length !== 2) {
    throw new Error("expected the matching launcher version and a disabled channel with two PT endpoints");
  }
  if (!/^\s*public static readonly bool OnlineUpdatesEnabled\s*=\s*false;/m.test(constants)
      || !/^\s*public static readonly bool LauncherSelfUpdatesEnabled\s*=\s*false;/m.test(constants)) {
    throw new Error("automatic application and launcher updates must be disabled");
  }
  for (const [name, url] of Object.entries(endpoints)) {
    const match = new RegExp('^\\s*public const string ' + name + '\\s*=\\s*"([^"]+)";', "m").exec(constants);
    if (match?.[1] !== url || !channel.sources.includes(url)) {
      throw new Error("unexpected PT launcher endpoint: " + name);
    }
  }
}

export function checkUpdateManifest(manifest, expectedVersion) {
  if (manifest?.schemaVersion !== 1 || manifest.product !== "DFL-PT-WEBUI Launcher") {
    throw new Error("expected a PT launcher executable manifest, not local channel settings");
  }
  if (typeof manifest.version !== "string" || !/^\d+\.\d+\.\d+$/.test(manifest.version)
      || manifest.version.split(".").some(part => Number(part) > 2147483647)) {
    throw new Error("invalid numeric launcher manifest version");
  }
  if (expectedVersion !== undefined && manifest.version !== launcherVersionNumber(expectedVersion)) {
    throw new Error("candidate differs from the expected launcher version");
  }
  if (typeof manifest.sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(manifest.sha256)
      || !Number.isSafeInteger(manifest.size) || manifest.size < 1024 ** 2 || manifest.size > 64 * 1024 ** 2) {
    throw new Error("invalid executable SHA-256 or size");
  }
  if (!Array.isArray(manifest.sources) || manifest.sources.length < 1 || manifest.sources.length > 4) {
    throw new Error("invalid launcher download sources");
  }
  for (const source of manifest.sources) {
    if (!["github", "gitee"].includes(source?.provider) || typeof source.url !== "string") {
      throw new Error("invalid PT release source");
    }
    const url = new URL(source.url);
    const prefix = "/" + project + "/releases/download/";
    if (!/^https:\/\/(github|gitee)\.com\/LeoSasion\/DFL-PT-WEBUI\/releases\/download\/[^/?#\\\s]+\/[^/?#\\\s]+$/.test(source.url)
        || /%(2f|5c|00)/i.test(source.url)
        || url.protocol !== "https:" || url.hostname !== source.provider + ".com" || url.port
        || url.username || url.password || !url.pathname.startsWith(prefix)
        || !/^[^/]+\/[^/]+$/.test(url.pathname.slice(prefix.length))) {
      throw new Error("expected an official PT release source");
    }
  }
}

export function checkMirrorAgreement(primary, mirror) {
  if (primary.version !== mirror.version || primary.size !== mirror.size
      || primary.sha256.toLowerCase() !== mirror.sha256.toLowerCase()) {
    throw new Error("candidate mirrors disagree about executable version, size or SHA-256");
  }
}
