# ShopAgent authentication

The reviewer demo creates a random local secret at launch and shares it between its loopback web client and NLIP service. **Dev sign-in** issues a short-lived test token for the demo catalog identity. The browser holds an opaque session cookie. The NLIP service verifies the token before the agent calls a tool. Closing the demo discards the credentials and sessions.

For a local OpenID Connect check, configure a Google OAuth **Web application** with `http://127.0.0.1:8080/auth/google` as an authorized redirect URI and add the intended test user to its consent configuration. Set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` through a local credential environment before launching the same loopback command. Use `127.0.0.1` in the browser so the callback origin matches. The Google option uses the authorization code flow and the service verifies the returned ID token with Google's keys.

The checked-in measurements use the development authentication path. The OAuth integration requires valid credentials and consent from the test account for a live provider check.
