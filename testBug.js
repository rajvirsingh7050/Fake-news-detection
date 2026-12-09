async function getUserData(userInput) {
  // Intentional SQL injection + O(N^2) loop for testing
  const query = "SELECT * FROM users WHERE username = '" + userInput + "'";
  const users = await queryDB(query);

  for (let i = 0; i < users.length; i++) {
    for (let j = 0; j < users.length; j++) {
      if (users[i].id === users[j].managerId) {
        console.log(users[i]);
      }
    }
  }
  return users;
}
