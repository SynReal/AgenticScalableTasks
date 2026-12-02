export const compositionCatalogError = (status, code, message) => Object.assign(new Error(message), {status, code});
