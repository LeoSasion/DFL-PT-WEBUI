export class CommandValidationError extends Error {
  constructor(message, code = "COMMAND_VALIDATION_FAILED", details) {
    super(message);
    this.name = "CommandValidationError";
    this.code = code;
    this.status = 400;
    this.details = details;
  }
}

export function validateParameterValue(schema, value) {
  if (schema.type === "boolean") {
    if (typeof value !== "boolean") {
      throw new CommandValidationError(`${schema.label} 必须是布尔值`, "PARAMETER_INVALID");
    }
    return value;
  }

  if (schema.type === "number") {
    if (schema.optional && value === "") return "";
    if ((schema.configKey || schema.optional || schema.id === "backupKeep")
        && (typeof value !== "number" && typeof value !== "string" || value === "")) {
      throw new CommandValidationError(`${schema.label} 必须是数字`, "PARAMETER_INVALID");
    }
    const number = typeof value === "number" ? value : Number(value);
    if (!Number.isFinite(number)) {
      throw new CommandValidationError(`${schema.label} 必须是数字`, "PARAMETER_INVALID");
    }
    if (schema.integer && !Number.isInteger(number)) {
      throw new CommandValidationError(`${schema.label} 必须是整数`, "PARAMETER_INVALID");
    }
    if (schema.min !== undefined && number < schema.min) {
      throw new CommandValidationError(
        `${schema.label} 不能小于 ${schema.min}`,
        "PARAMETER_OUT_OF_RANGE",
      );
    }
    if (schema.max !== undefined && number > schema.max) {
      throw new CommandValidationError(
        `${schema.label} 不能大于 ${schema.max}`,
        "PARAMETER_OUT_OF_RANGE",
      );
    }
    return number;
  }

  if (schema.type === "select") {
    if (schema.configKey === "archi" && typeof value === "string" && /^(df|liae)(-[udtc]+)?$/.test(value)
        && new Set(value.split("-")[1] ?? "").size === (value.split("-")[1] ?? "").length) return value;
    const option = schema.options.find((candidate) => String(candidate.value) === String(value));
    if (!option) {
      throw new CommandValidationError(`${schema.label} 的选项不受支持`, "PARAMETER_INVALID");
    }
    return option.value;
  }

  if (schema.type === "text") {
    if (typeof value !== "string" || value.length > (schema.maxLength ?? 120) || /[\u0000-\u001f]/.test(value)) {
      throw new CommandValidationError(`${schema.label} 的格式不合法`, "PARAMETER_INVALID");
    }
    if (value === "") return value;
    if (schema.format === "gpu-indexes" && !/^\d+(,\d+)*$/.test(value)) {
      throw new CommandValidationError(
        `${schema.label} 只接受 0 或 0,1 这类格式`,
        "PARAMETER_INVALID",
      );
    }
    if (
      schema.format === "time-code"
      && !/^(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:\.\d{1,3})?$/.test(value)
    ) {
      throw new CommandValidationError(
        `${schema.label} 需使用 HH:MM:SS.mmm 格式`,
        "PARAMETER_INVALID",
      );
    }
    if (
      schema.format === "model-name"
      && (/[/\\:*?"<>|\u0000-\u001f]/.test(value) || value.trim() !== value)
    ) {
      throw new CommandValidationError(
        `${schema.label} 包含不允许的字符`,
        "PARAMETER_INVALID",
      );
    }
    return value;
  }

  throw new CommandValidationError(`未知参数类型：${schema.type}`, "PARAMETER_SCHEMA_INVALID");
}
